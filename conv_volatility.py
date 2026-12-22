"""Expanding-window SPY realized volatility forecasts for calendar quarters."""

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from wheel_search import ROOT


LOOKBACK = 126
SEEDS = (11, 29, 47)
EPOCHS = 60
OUT = ROOT / "conv1d"


def spy_returns(prices):
    archive = pd.read_parquet(ROOT / "raw/supplement_underlying.parquet")
    archive.index = pd.to_datetime(archive.date).dt.as_unit("ms")
    archive = archive.sort_index()
    # Never divide adjusted prices from two different vendors.
    older = np.log(archive.adjusted_close).diff().loc[:prices.index[0]]
    recent = np.log(prices["Adj Close"]).diff().iloc[1:]
    returns = pd.concat([older.iloc[1:], recent], verify_integrity=True)
    if not returns.index.is_monotonic_increasing or not np.isfinite(returns).all():
        raise ValueError("Invalid SPY return history")
    return returns


def annual_vol(returns):
    return returns.std(ddof=1) * math.sqrt(252)


def feature_matrix(past):
    features = pd.DataFrame({"ret": past, "abs": past.abs()})
    for days in (5, 21, 63):
        features[f"log_rv_{days}"] = np.log(past.rolling(days).std().clip(lower=1e-6))
    return features.to_numpy(dtype=np.float32)


def training_data(returns, quarter, *, provisional=False):
    # Slice before feature construction, label construction and normalization.
    past = returns.loc[returns.index < quarter.start_time]
    months = past.index.to_period("M")
    if months[-1] != quarter.start_time.to_period("M") - 1:
        raise ValueError("Need the prior month's closing history")
    data = feature_matrix(past)
    ends = np.flatnonzero(~months.duplicated(keep="last"))
    if provisional:
        # Match a mid-month forecast to historical observations at the same
        # calendar day, without treating the current incomplete month as a label.
        ends = ends[:-1]
        as_of = past.index[-1].day
    observations, targets, label_ends = [], [], []
    # A month-end anchor creates one example for the next three whole months.
    # Overlapping labels increase training density, NOT independent sample size.
    for i, stop in enumerate(ends[:-3]):
        end = ends[i + 3]
        feature_end = stop
        if provisional:
            cutoff = months[stop].start_time + pd.Timedelta(days=as_of - 1)
            feature_end = past.index.searchsorted(min(past.index[stop], cutoff), side="right") - 1
        if feature_end < LOOKBACK + 62 - 1:
            continue
        if months[end] != months[stop] + 3:
            raise ValueError("Missing calendar month in training history")
        observations.append(data[feature_end + 1 - LOOKBACK:feature_end + 1].T)
        targets.append(math.log(annual_vol(past.iloc[stop + 1:end + 1])))
        label_ends.append(past.index[end])
    if not targets:
        raise ValueError("Insufficient SPY history for quarterly targets")
    x = np.stack(observations)
    y = np.array(targets, dtype=np.float32)
    last = data[-LOOKBACK:].T[None]
    if not all(np.isfinite(a).all() for a in (x, y, last)):
        raise ValueError("Non-finite features or targets")
    return x, y, last, label_ends[-1]


def network(channels):
    return nn.Sequential(
        nn.Conv1d(channels, 8, kernel_size=5), nn.SiLU(), nn.AvgPool1d(2),
        nn.Conv1d(8, 4, kernel_size=5), nn.SiLU(), nn.AdaptiveAvgPool1d(3),
        nn.Flatten(), nn.Linear(12, 1), nn.Flatten(start_dim=0),
    )


def predict(returns, quarter, seeds=SEEDS, epochs=EPOCHS, *, provisional=False):
    x, y, last, end = training_data(returns, quarter, provisional=provisional)
    mean = x.mean(axis=(0, 2), keepdims=True)
    scale = x.std(axis=(0, 2), keepdims=True).clip(min=1e-6)
    train = torch.from_numpy((x - mean) / scale)
    test = torch.from_numpy((last - mean) / scale)
    target = torch.from_numpy((y - y.mean()) / max(y.std(), 1e-6))
    forecasts = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = network(x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(train), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            forecasts.append(math.exp(model(test).item() * y.std() + y.mean()))
    value = float(np.mean(forecasts))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid volatility forecast")
    return dict(conv_vol=value, seed_std=float(np.std(forecasts)), samples=len(y), last_label=end)


def preview(returns, predictor=predict):
    q = returns.index[-1].to_period("Q") + 1
    prediction = predictor(returns, q, provisional=True)
    return dict(quarter=str(q), as_of=returns.index[-1], provisional=True, **prediction)


def forecast_quarters(returns, quarters, predictor=predict):
    torch.set_num_threads(1)
    rows = []
    for q in quarters:
        past = returns.loc[returns.index < q.start_time]
        prediction = predictor(past, q)
        previous = annual_vol(past.loc[past.index >= (q - 1).start_time])
        trailing = annual_vol(past.tail(20))
        rows.append(dict(quarter=str(q), as_of=past.index[-1], prior_vol=previous,
                         trailing_vol=trailing, **prediction))
        print(f"{q} through {past.index[-1].date()}: {prediction['conv_vol']:.2%} "
              f"from {prediction['samples']} training windows", flush=True)
    return pd.DataFrame(rows)


def evaluate(returns, forecasts, models=("conv",)):
    actual = []
    for label in forecasts.quarter:
        q = pd.Period(label, freq="Q")
        block = returns.loc[returns.index.to_period("Q") == q]
        # Score only after a subsequent quarter has begun.
        actual.append(annual_vol(block) if returns.index[-1] >= (q + 1).start_time else np.nan)
    scored = forecasts.assign(actual_vol=actual)
    complete = scored.dropna(subset=["actual_vol"])
    metrics = []
    for name in (*models, "prior", "trailing"):
        col = f"{name}_vol"
        if not np.isfinite(complete[col]).all():
            raise ValueError(f"Incomplete forecasts for {name}")
        error = 100 * (complete[col] - complete.actual_vol)
        metrics.append(dict(forecast=col, quarters=len(error), mae_pp=error.abs().mean(),
                            rmse_pp=math.sqrt((error ** 2).mean())))
    return scored, pd.DataFrame(metrics)

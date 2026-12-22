"""Forecast the next five trading sessions, updating the models once per trading week."""

import numpy as np
import pandas as pd
import torch

from compare_volatility import MODELS, garch_forecast, regression_forecasts, variance_path
from conv_volatility import EPOCHS, LOOKBACK, SEEDS, feature_matrix, network, spy_returns
from wheel_search import ROOT


OUT = ROOT / "weekly_comparison"
HORIZON = 5


def training_set(returns, windows, stop):
    # windows[i] ends at return i + LOOKBACK - 1. Sample every fifth
    # session from a fixed origin, using only labels complete by the cutoff.
    ends = np.arange(LOOKBACK - 1 + 62, stop - HORIZON + 1, HORIZON)
    if not len(ends):
        raise ValueError("No complete weekly labels")
    train = windows[ends - LOOKBACK + 1]
    future = returns.to_numpy()[ends[:, None] + np.arange(1, HORIZON + 1)]
    target = np.log(future.std(axis=1, ddof=1).clip(min=1e-8) * np.sqrt(252))
    return train, target.astype(np.float32), returns.index[ends[-1] + HORIZON]


class OnlineConv:
    """Keep the initial scaler, model and Adam state between weekly updates."""

    def __init__(self):
        self.members = []

    def update(self, x, y, test):
        first = not self.members
        if first:
            self.mean = x.mean(axis=(0, 2), keepdims=True)
            self.scale = x.std(axis=(0, 2), keepdims=True).clip(min=1e-6)
            self.center, self.sd = y.mean(), max(y.std(), 1e-6)
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = network(x.shape[1])
                self.members.append((model, torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)))
        train = torch.from_numpy((x - self.mean) / self.scale)
        target = torch.from_numpy((y - self.center) / self.sd)
        inputs = torch.from_numpy((test - self.mean) / self.scale)
        forecasts = []
        for model, optimizer in self.members:
            model.train()
            for _ in range(EPOCHS if first else 1):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(train), target)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                forecasts.append(np.exp(model(inputs).numpy() * self.sd + self.center))
        return np.mean(forecasts, axis=0)


def weekly_garch(history, updates):
    fit = garch_forecast(history, horizon=HORIZON)
    omega, alpha, beta = (fit[key] for key in ("omega", "alpha", "beta"))
    mean = history.mean()
    squared = np.square(100 * (history.to_numpy() - mean))
    variance = variance_path(squared, omega, alpha, beta)[-1]
    predictions = [fit["garch_vol"]]
    persistence = alpha + beta
    long_run = omega / (1 - persistence)
    weight = np.mean(persistence ** np.arange(HORIZON))
    for r in updates:
        variance = omega + alpha * (100 * (r - mean)) ** 2 + beta * variance
        predictions.append(np.sqrt(252 * (long_run + (variance - long_run) * weight)) / 100)
    return predictions


def forecasts(returns, trade_dates):
    torch.set_num_threads(1)
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("Expected sorted unique returns")
    locations = returns.index.get_indexer(trade_dates)
    if locations[0] < 1 or not (np.diff(locations) == 1).all():
        raise ValueError("Expected contiguous trading sessions")
    # Features are trailing only. Vectorize inference within each week, not training.
    windows = np.lib.stride_tricks.sliding_window_view(feature_matrix(returns), LOOKBACK, axis=0)
    conv = OnlineConv()
    batches = []
    positions = pd.Series(locations - 1, index=trade_dates)
    for i, (_, week) in enumerate(positions.groupby(trade_dates.to_period("W-FRI")), 1):
        cutoff = week.iloc[0]
        train, y, last_label = training_set(returns, windows, cutoff)
        test = windows[week.to_numpy() - LOOKBACK + 1]
        har, tree = regression_forecasts(train, y, test)
        garch = weekly_garch(returns.iloc[:cutoff + 1], returns.iloc[cutoff + 1:week.iloc[-1] + 1])
        cnn = conv.update(train, y, test)
        frame = pd.DataFrame(dict(trade_date=week.index, as_of=returns.index[week.to_numpy()],
                                  fit_end=returns.index[cutoff], last_label=last_label,
                                  samples=len(y), conv_vol=cnn, garch_vol=garch, har_vol=har, xgb_vol=tree))
        batches.append(frame)
        if i == 1 or i % 25 == 0:
            print(f"Week {i}: fit through {returns.index[cutoff].date()}, {len(y)} completed labels", flush=True)
    result = pd.concat(batches, ignore_index=True)
    for n in (5, 20):
        result[f"trailing{n}_vol"] = returns.rolling(n).std().iloc[locations - 1].to_numpy() * np.sqrt(252)
    return result


def score(returns, predictions):
    # Only score after forecasting; never substitute partial windows at the end.
    actual = returns.rolling(HORIZON).std().shift(-HORIZON) * np.sqrt(252)
    scored = predictions.assign(actual_vol=predictions.as_of.map(actual))
    scored["target_end"] = scored.as_of.map(returns.index.to_series().shift(-HORIZON))
    rows = []
    complete = scored.dropna(subset=["actual_vol"])
    for subset, block in [("rolling", complete), ("nonoverlap", complete.iloc[::HORIZON])]:
        for name in (*MODELS, "trailing5", "trailing20"):
            error = 100 * (block[f"{name}_vol"] - block.actual_vol)
            if not np.isfinite(error).all():
                raise ValueError(f"Missing {name} predictions")
            rows.append(dict(sample=subset, model=name, windows=len(error),
                             mae_pp=error.abs().mean(), rmse_pp=np.sqrt((error ** 2).mean())))
    return scored, pd.DataFrame(rows)


def main():
    prices = pd.read_parquet(ROOT / "sized/spy_options_sessions.parquet").set_index("quote_date").sort_index()
    dates = pd.read_parquet(ROOT / "walk_forward/walk_forward_daily.parquet").index
    returns = spy_returns(prices)
    predictions = forecasts(returns, dates)
    scored, errors = score(returns, predictions)
    OUT.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUT / "forecasts.csv", index=False)
    errors.to_csv(OUT / "forecast_errors.csv", index=False)
    print(errors.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

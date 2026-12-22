"""Apply rolling five-session forecasts to the existing quarterly risk schedule."""

from dataclasses import replace

import numpy as np
import pandas as pd

from compare_volatility import MODELS
from conv_wheel import run_backtests
from walk_forward import GRID
from weekly_volatility import OUT
from wheel_search import ROOT, load_market


FORECASTS = (*MODELS, "trailing5", "trailing20")


def policies(schedule, predictions, calendar):
    rules = {rule.label: rule for rule in GRID}
    dates = calendar[calendar >= schedule.first_session.min()]
    if not pd.DatetimeIndex(predictions.trade_date).as_unit("ns").equals(dates.as_unit("ns")):
        raise ValueError("Predictions must cover every forward session in order")
    previous = calendar.to_series().shift()
    if not (predictions.as_of.eq(predictions.trade_date.map(previous))
            & predictions.last_label.le(predictions.fit_end)
            & predictions.fit_end.le(predictions.as_of)).all():
        raise ValueError("Forecast not available at the prior close")
    base = {}
    for row in schedule.itertuples():
        quarter = pd.Period(row.quarter, freq="Q")
        sessions = dates[dates.to_period("Q") == quarter]
        if (not len(sessions) or row.first_session != sessions[0] or row.last_session != sessions[-1]
                or row.fit_end != previous.at[sessions[0]]):
            raise ValueError(f"Stale or late risk schedule in {quarter}")
        base.update(dict.fromkeys(sessions, rules[row.label] if row.label != "cash" else None))
    if set(base) != set(dates):
        raise ValueError("Incomplete risk schedule")
    variants = {"walk_forward": base}
    for model in FORECASTS:
        forecasts = predictions[f"{model}_vol"].to_numpy()
        if not (np.isfinite(forecasts) & (forecasts > 0)).all():
            raise ValueError(f"Invalid volatility for {model}")
        for dual in (False, True):
            label = model + ("_strike_vrp" if dual else "_strike")
            variants[label] = {
                date: replace(base[date], strike_vol=vol, spread_vol=vol if dual else None)
                if base[date] is not None else None
                for date, vol in zip(dates, forecasts, strict=True)
            }
    return variants


def matched_comparison(weekly):
    quarterly = pd.read_csv(ROOT / "model_comparison/comparison.csv").set_index("strategy")
    weekly = weekly.set_index("strategy")
    controls = ["walk_forward", "first_fit", "legacy_4pct", "buy_hold", "dip_dca", "rsi_sma", "cash"]
    for col in ("total_return", "sharpe", "max_drawdown"):
        np.testing.assert_allclose(weekly.loc[controls, col], quarterly.loc[controls, col],
                                   rtol=1e-9, atol=1e-10, equal_nan=True)
    common = [m + suffix for m in MODELS for suffix in ("_strike", "_strike_vrp")]
    comparison = pd.DataFrame(index=pd.Index(common, name="strategy"))
    for col in ("total_return", "max_drawdown", "sharpe", "puts", "assignments"):
        comparison[f"weekly_{col}"] = weekly[col]
        comparison[f"quarterly_{col}"] = quarterly[col]
        comparison[f"change_{col}"] = weekly[col] - quarterly[col]
    return comparison


def main():
    prices, inputs, quotes = load_market()
    schedule = pd.read_csv(ROOT / "walk_forward/walk_forward_quarters.csv",
                           parse_dates=["fit_end", "first_session", "last_session"],
                           usecols=["quarter", "fit_end", "first_session", "last_session", "label"])
    predictions = pd.read_csv(OUT / "forecasts.csv",
                              parse_dates=["trade_date", "as_of", "fit_end", "last_label"],
                              usecols=["trade_date", "as_of", "fit_end", "last_label",
                                       *(f"{name}_vol" for name in FORECASTS)])
    variants = policies(schedule, predictions, prices.index)
    live = prices.loc[predictions.trade_date]
    comparison = run_backtests(prices, live, inputs, quotes, variants, OUT)
    matched_comparison(comparison).to_csv(OUT / "weekly_vs_quarterly.csv")


if __name__ == "__main__":
    main()

"""Select SMA/RSI lookbacks on 2022-24, validate in 2025, and test in 2026."""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from rsi import calculate_rsi


def simulate(close, open_, entries, exits, start, stop, capital, max_positions, fee, log=False):
    cash = capital
    positions = {}
    marks = {}
    trades = []
    equity = []
    trade_count = 0
    buy_count = 0
    peak = capital
    max_drawdown = 0.0
    dates = close.index
    symbols = close.columns
    closes, opens = close.to_numpy(), open_.to_numpy()
    buys, sells = entries.to_numpy(), exits.to_numpy()
    for day in range(start, stop):
        # Each order expires at the next session's open if no open is available.
        if day > start:
            orders = [(i, False) for i in np.flatnonzero(sells[day - 1]) if i in positions]
            orders += [(i, True) for i in np.flatnonzero(buys[day - 1]) if i not in positions]
            for i, buying in orders:
                price = opens[day, i]
                if not np.isfinite(price) or price <= 0:
                    continue
                if buying:
                    slots = max_positions - len(positions)
                    if slots <= 0 or cash <= 0:
                        continue
                    units = cash / slots / (price * (1 + fee))
                    positions[i] = units
                    marks[i] = price
                    buy_count += 1
                else:
                    units = positions.pop(i)
                    marks.pop(i)
                notional = units * price
                commission = notional * fee
                cash += (-notional if buying else notional) - commission
                trade_count += 1
                if log:
                    trades.append({
                        "symbol": symbols[i], "side": "buy" if buying else "sell",
                        "signal_date": dates[day - 1].date().isoformat(),
                        "execution_date": dates[day].date().isoformat(),
                        "adjusted_open": price, "adjusted_units": units,
                        "notional": notional, "fee": commission, "cash_after": cash,
                    })

        for i in positions:
            if np.isfinite(closes[day, i]):
                marks[i] = closes[day, i]
        value = cash + sum(units * marks[i] for i, units in positions.items())
        peak = max(peak, value)
        max_drawdown = max(max_drawdown, 1 - value / peak)
        if log:
            equity.append({"date": dates[day].date().isoformat(), "cash": cash, "value": value})

    return {
        "first_session": dates[start].date().isoformat(),
        "last_session": dates[stop - 1].date().isoformat(),
        "starting_cash": capital, "ending_value": value, "ending_cash": cash,
        "return": value / capital - 1, "max_drawdown": max_drawdown,
        "trades": trade_count, "closed_positions": trade_count - buy_count,
        "ending_positions": [
            {"symbol": symbols[i], "adjusted_units": units, "value": units * marks[i],
             "stale_close": not np.isfinite(closes[stop - 1, i])}
            for i, units in positions.items()
        ],
    }, trades, equity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/sp500/daily_prices.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/sp500/backtest.json"))
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument("--max-positions", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=5)
    args = parser.parse_args()
    if (not math.isfinite(args.capital) or args.capital <= 0 or args.max_positions < 1
            or not math.isfinite(args.cost_bps) or not 0 <= args.cost_bps < 10_000):
        parser.error("Provide positive capital and position limit, and costs from 0 to under 10,000 bps")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input")

    prices = pd.read_parquet(args.input, columns=["Date", "Symbol", "Open", "Close", "Adj Close"])
    close = prices.pivot(index="Date", columns="Symbol", values="Adj Close").sort_index().sort_index(axis=1)
    # Convert the open to the same split/dividend-adjusted basis as the close.
    prices["Adjusted Open"] = prices["Open"] * prices["Adj Close"] / prices["Close"]
    open_ = prices.pivot(index="Date", columns="Symbol", values="Adjusted Open").reindex_like(close)

    def period(first, end):
        start, stop = close.index.searchsorted(pd.to_datetime([first, end]))
        if start == stop:
            raise ValueError(f"No prices for period {first} through {end} (exclusive)")
        return start, stop

    training = period("2022-01-01", "2025-01-01")
    validation = period("2025-01-01", "2026-01-01")
    application = period("2026-01-01", "2027-01-01")
    short_windows, long_windows, rsi_windows = (20, 50, 75), (100, 150, 200), (7, 14, 21)
    averages = {w: close.rolling(w, min_periods=w).mean() for w in short_windows + long_windows}
    rsis = {w: calculate_rsi(close, w) for w in rsi_windows}

    def run(params, dates, log=False):
        short, long, rsi = params
        spread = averages[short] - averages[long]
        previous = spread.shift()
        entries = (spread > 0) & (previous <= 0) & (rsis[rsi] < 30)
        exits = (spread < 0) & (previous >= 0) & (rsis[rsi] > 70)
        return simulate(
            close, open_, entries, exits, *dates, args.capital, args.max_positions,
            args.cost_bps / 10_000, log,
        )

    candidates = []
    for params in product(short_windows, long_windows, rsi_windows):
        metrics, _, _ = run(params, training)
        candidates.append((params, metrics))
    active = [(params, metrics) for params, metrics in candidates if metrics["trades"] > 0]
    if not active:
        raise ValueError("No candidate generated a training trade under the fixed RSI thresholds")
    selected, train_metrics = max(active, key=lambda item: (item[1]["return"], -item[1]["max_drawdown"]))
    validation_metrics, _, _ = run(selected, validation)
    application_metrics, trades, equity = run(selected, application, log=True)
    report = {
        "selected_windows": dict(zip(("short_sma", "long_sma", "rsi"), selected)),
        "selection": "Highest 2022-24 net return among candidates with trades, then lowest drawdown",
        "signal_rules": "Golden cross with RSI < 30 buys; death cross with RSI > 70 sells",
        "execution": "Next market session adjusted open; sells before buys, ticker order within side",
        "sizing": "Long-only fractional adjusted units; available cash divided by remaining slots",
        "max_positions": args.max_positions,
        "cost_bps_per_side": args.cost_bps,
        "universe": "Constituent snapshot, subject to survivorship bias",
        "training_candidates": [
            {"windows": params, "return": metrics["return"], "max_drawdown": metrics["max_drawdown"],
             "trades": metrics["trades"], "closed_positions": metrics["closed_positions"]}
            for params, metrics in candidates
        ],
        "training": train_metrics, "validation": validation_metrics, "2026_ytd": application_metrics,
        "2026_trades": trades, "2026_daily_equity": equity,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Selected short SMA, long SMA, RSI: {selected}")
    for name, metrics in (("Training", train_metrics), ("Validation", validation_metrics),
                          ("2026 YTD", application_metrics)):
        print(f"{name}: ${metrics['starting_cash']:,.2f} -> ${metrics['ending_value']:,.2f} "
              f"({metrics['return']:+.2%}), {metrics['trades']} trades")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

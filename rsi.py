"""Calculate Wilder RSI for daily closing prices."""

from __future__ import annotations

import argparse
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


def calculate_rsi(closes: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Return RSI with the same date index and ticker columns as closes.

    The first value requires window + 1 consecutive closes. Missing prices
    restart the calculation for that ticker. A flat window has RSI 50.
    """
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 1:
        raise ValueError("window must be a positive integer")
    if not closes.index.is_unique or not closes.index.is_monotonic_increasing:
        raise ValueError("closes must have unique dates in ascending order")

    values = closes.to_numpy(dtype=float, na_value=np.nan)
    result = np.full(values.shape, np.nan)
    for column, prices in enumerate(values.T):
        previous = np.nan
        count = 0
        average_gain = average_loss = 0.0
        for row, price in enumerate(prices):
            if np.isnan(price):
                previous = np.nan
                count = 0
                average_gain = average_loss = 0.0
                continue
            change = price - previous
            previous = price
            if np.isnan(change):
                continue

            gain = max(change, 0.0)
            loss = max(-change, 0.0)
            if count < window:
                # Seed Wilder's smoothing with the mean of the first changes.
                count += 1
                average_gain += gain / window
                average_loss += loss / window
                if count < window:
                    continue
            else:
                average_gain += (gain - average_gain) / window
                average_loss += (loss - average_loss) / window

            total = average_gain + average_loss
            result[row, column] = 100 * (average_gain / total) if total else 50.0

    return pd.DataFrame(result, index=closes.index, columns=closes.columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=14, help="Lookback in trading days")
    parser.add_argument("--input", type=Path, default=Path("data/sp500/daily_prices.parquet"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--price-column", choices=("Close", "Adj Close"), default="Adj Close")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be a positive integer")

    prices = pd.read_parquet(args.input, columns=["Date", "Symbol", args.price_column])
    closes = prices.pivot(index="Date", columns="Symbol", values=args.price_column).sort_index()
    rsi = calculate_rsi(closes, args.window)
    price_name = args.price_column.lower().replace(" ", "_")
    output = args.output or args.input.with_name(f"rsi_{args.window}_{price_name}.parquet")
    if output.resolve() == args.input.resolve():
        parser.error("--output must differ from --input")
    rsi.to_parquet(output)
    print(f"Saved {rsi.count().sum():,} RSI values across {rsi.shape[1]} tickers to {output}")


if __name__ == "__main__":
    main()

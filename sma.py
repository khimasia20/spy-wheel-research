"""Calculate short and long simple moving averages for daily closing prices."""

from __future__ import annotations

import argparse
from numbers import Integral
from pathlib import Path

import pandas as pd


def calculate_sma(
    closes: pd.DataFrame, short_window: int = 50, long_window: int = 200
) -> pd.DataFrame:
    """Return both averages with columns grouped by lookback and ticker."""
    if any(isinstance(w, bool) or not isinstance(w, Integral) for w in (short_window, long_window)):
        raise ValueError("SMA windows must be integers")
    if not 1 <= short_window < long_window:
        raise ValueError("SMA windows must satisfy 1 <= short_window < long_window")
    if not closes.index.is_unique or not closes.index.is_monotonic_increasing:
        raise ValueError("closes must have unique dates in ascending order")

    return pd.concat(
        {
            f"SMA_{window}": closes.rolling(window=window, min_periods=window).mean()
            for window in (short_window, long_window)
        },
        axis=1,
        names=["Indicator", "Symbol"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-window", type=int, default=50, help="Short lookback in trading days")
    parser.add_argument("--long-window", type=int, default=200, help="Long lookback in trading days")
    parser.add_argument("--input", type=Path, default=Path("data/sp500/daily_prices.parquet"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--price-column", choices=("Close", "Adj Close"), default="Adj Close")
    args = parser.parse_args()
    if not 1 <= args.short_window < args.long_window:
        parser.error("windows must satisfy 1 <= short-window < long-window")

    price_name = args.price_column.lower().replace(" ", "_")
    output = args.output or args.input.with_name(
        f"sma_{args.short_window}_{args.long_window}_{price_name}.parquet"
    )
    if output.resolve() == args.input.resolve():
        parser.error("--output must differ from --input")

    prices = pd.read_parquet(args.input, columns=["Date", "Symbol", args.price_column])
    closes = prices.pivot(index="Date", columns="Symbol", values=args.price_column).sort_index()
    averages = calculate_sma(closes, args.short_window, args.long_window)
    averages.to_parquet(output)
    print(f"Saved {averages.count().sum():,} SMA values across {closes.shape[1]} tickers to {output}")


if __name__ == "__main__":
    main()

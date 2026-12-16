"""Export only the Dubach SPY archive and New York Fed rates for GitHub."""

import json
from pathlib import Path
from shutil import copyfile

import pandas as pd

from prepare_spy_history import KEY, RAW, START, archive_quotes
from rsi import calculate_rsi
from sma import calculate_sma


SAMPLE = Path(__file__).resolve().parent / "sample"
END = "2025-12-12"


def public_prices():
    p = pd.read_parquet(RAW / "supplement_underlying.parquet")
    p.index = pd.to_datetime(p.date).dt.as_unit("ms").rename("quote_date")
    p = p.sort_index().loc["2020-12-15":END]
    if not (p.symbol.eq("SPY").all() and p.split_coefficient.eq(1).all()):
        raise ValueError("Check for non-SPY prices or stock splits")
    p = p.rename(columns={"symbol": "Symbol", "adjusted_close": "Adj Close",
                          "dividend_amount": "Dividends", "volume": "Volume",
                          "open": "Open", "high": "High", "low": "Low", "close": "Close"})
    p = p[["Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]].copy()
    p["Stock Splits"] = 0.0
    p["Adj Open"] = p.Open * p["Adj Close"] / p.Close
    closes = p["Adj Close"].to_frame("SPY")
    p["RSI_7"] = calculate_rsi(closes, 7).SPY
    p = p.join(calculate_sma(closes, 75, 200).xs("SPY", level=1, axis=1))
    return p.loc[START:END]


def main():
    prices = public_prices()
    # Read the public source directly, never the mixed-vendor research files.
    quotes = pd.concat([archive_quotes(y) for y in range(2021, 2026)], ignore_index=True)
    quotes = quotes[quotes.quote_date.isin(prices.index)].sort_values(KEY, ignore_index=True)
    if (len(prices) != 1003 or prices.isna().any().any() or len(quotes) != 1_086_742
            or not pd.DatetimeIndex(quotes.quote_date.unique()).equals(prices.index)
            or quotes.duplicated(KEY).any() or not quotes.source.eq("Dubach").all()
            or not quotes.symbol.eq("SPY").all() or quotes.bid_size.isna().any()):
        raise ValueError("Unexpected public sample coverage")
    raw = pd.DataFrame(json.loads((RAW / "effr.json").read_text())["refRates"])
    rates = raw.loc[raw.type.eq("EFFR"), ["effectiveDate", "percentRate"]].sort_values("effectiveDate")
    if len(rates) != 1583 or rates.effectiveDate.duplicated().any() or rates.isna().any().any():
        raise ValueError("Unexpected rate coverage")
    for name in ("spy", "options"):
        (SAMPLE / "data" / name).mkdir(parents=True, exist_ok=True)
    copyfile(RAW / "supplement_LICENSE.txt", SAMPLE / "LICENSE-Dubach.txt")
    for frame, path in [(quotes, "options/spy_mon_fri_eod"), (prices.reset_index(), "spy/spy_options_sessions"),
                        (rates, "spy/effr")]:
        dest = SAMPLE / "data" / (path + ".parquet")
        frame.to_parquet(dest, compression="zstd", index=False)
        print(dest.name, len(frame), dest.stat().st_size)


if __name__ == "__main__":
    main()

"""Download current S&P 500 constituents' daily Yahoo Finance prices."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf


CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/"
    "s-and-p-500-companies/main/data/constituents.csv"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument(
        "--end", default=datetime.now(ZoneInfo("America/New_York")).date().isoformat(),
        help="Exclusive end date; defaults to today, excluding the unfinished session.",
    )
    parser.add_argument("--output", type=Path, default=Path("data/sp500"))
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--refresh", action="store_true", help="Replace cached price files.")
    args = parser.parse_args()
    if pd.Timestamp(args.start) >= pd.Timestamp(args.end) or args.batch_size < 1:
        parser.error("start must precede end and batch-size must be positive")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    prices_dir = output / "prices"
    prices_dir.mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(output / ".yfinance_cache"))
    # Keep one universe snapshot when resuming an interrupted run.
    snapshot = output / "constituents.csv"
    constituents = pd.read_csv(snapshot if snapshot.exists() and not args.refresh else CONSTITUENTS_URL)
    constituents["Yahoo_Symbol"] = constituents["Symbol"].str.replace(".", "-", regex=False)
    constituents.to_csv(snapshot, index=False)
    symbols = constituents["Yahoo_Symbol"].tolist()
    frames = {}
    errors = {}
    old_manifest_path = output / "manifest.json"
    old_manifest = json.loads(old_manifest_path.read_text()) if old_manifest_path.exists() else {}
    cache_matches = (old_manifest.get("start") == args.start and old_manifest.get("end_exclusive") == args.end)
    for symbol in symbols:
        cached = prices_dir / f"{symbol}.csv"
        if cache_matches and cached.exists() and not args.refresh:
            frame = pd.read_csv(cached, parse_dates=["Date"])
            if not frame.empty:
                frames[symbol] = frame

    def save_manifest() -> None:
        manifest = {
            "source": "Yahoo Finance via yfinance",
            "yfinance_version": yf.__version__,
            "constituents_source": CONSTITUENTS_URL,
            "retrieved_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "start": args.start,
            "end_exclusive": args.end,
            "universe": "Current constituents snapshot; NOT historical index membership",
            "survivorship_bias": True,
            "requested_symbols": len(symbols),
            "downloaded_symbols": len(frames),
            "failed_symbols": {s: errors.get(s, "No valid price rows") for s in symbols if s not in frames},
            "adjustment": "auto_adjust=False; retain Close and Yahoo Adj Close separately",
            "missing_data": "Not forward-filled; inspect coverage.csv for shorter histories",
        }
        old_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save_manifest()
    for attempt in range(3):
        pending = [symbol for symbol in symbols if symbol not in frames]
        if not pending:
            break
        if attempt:
            time.sleep(5 * attempt)
        batch_size = args.batch_size if attempt == 0 else 1
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            print(f"Attempt {attempt + 1}: {offset + 1}-{min(offset + batch_size, len(pending))}/{len(pending)}", flush=True)
            try:
                data = yf.download(
                    batch, start=args.start, end=args.end, interval="1d",
                    auto_adjust=False, actions=True, group_by="ticker",
                    threads=4, progress=False, timeout=30,
                )
                for symbol in batch:
                    try:
                        frame = data[symbol].copy() if isinstance(data.columns, pd.MultiIndex) else data.copy()
                        frame = frame.dropna(subset=["Close"])
                        if frame.empty:
                            raise ValueError("No valid daily closing prices returned")
                        frame.index = pd.to_datetime(frame.index).tz_localize(None)
                        frame.index.name = "Date"
                        frame = frame.loc[~frame.index.duplicated()].sort_index()
                        frame = frame.loc[(frame.index >= args.start) & (frame.index < args.end)]
                        if frame.empty or (frame["Close"] <= 0).any():
                            raise ValueError("Empty or nonpositive price series")
                        frame = frame.reset_index()
                        frame.insert(1, "Symbol", symbol)
                        frame.to_csv(prices_dir / f"{symbol}.csv", index=False)
                        frames[symbol] = frame
                        errors.pop(symbol, None)
                    except (KeyError, ValueError, AttributeError) as exc:
                        errors[symbol] = str(exc)
            except Exception as exc:
                errors.update({symbol: str(exc) for symbol in batch})
            save_manifest()
            if offset == 0 and not frames:
                print("First batch returned no prices; stopping to avoid hundreds of failed requests.", flush=True)
                print("See manifest.json. Rerun this command after connectivity is restored.", flush=True)
                return 1
            time.sleep(1)

    if frames:
        combined = pd.concat(frames.values(), ignore_index=True).sort_values(["Date", "Symbol"])
        combined.to_parquet(output / "daily_prices.parquet", index=False)
        combined.to_csv(output / "daily_prices.csv", index=False)
        combined.pivot(index="Date", columns="Symbol", values="Close").to_csv(output / "close.csv")
        if "Adj Close" in combined:
            combined.pivot(index="Date", columns="Symbol", values="Adj Close").to_csv(output / "adjusted_close.csv")
        coverage = combined.groupby("Symbol").agg(first_date=("Date", "min"), last_date=("Date", "max"), rows=("Date", "size"))
        constituents.merge(coverage, left_on="Yahoo_Symbol", right_index=True, how="left").to_csv(output / "coverage.csv", index=False)
        print(f"Saved {len(combined):,} daily rows for {len(frames)}/{len(symbols)} symbols to {output.resolve()}", flush=True)
    else:
        print("No prices downloaded. See manifest.json for failures.", flush=True)
    return 0 if len(frames) == len(symbols) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Download ThetaData SPY end-of-day options with Monday or Friday expirations."""

import argparse
from datetime import date, datetime, timedelta
from io import BytesIO
import os
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import pandas as pd
from thetadata import ThetaClient


AUTH_FILE = Path(__file__).resolve().parent / "data" / "theta-terminal" / ".env"
CONTRACT_DAY = ["quote_date", "symbol", "expiration", "strike", "right"]


def fetch_chunk(client: ThetaClient | None, start: date, end: date) -> pd.DataFrame:
    params = dict(
        symbol="SPY", expiration="*", strike="*", right="both",
        start_date=start, end_date=end,
    )
    if client is None:
        query = urlencode({**params, "format": "csv"})
        with urlopen(f"http://127.0.0.1:25503/v3/option/history/eod?{query}", timeout=180) as response:
            data = pd.read_csv(BytesIO(response.read()))
    else:
        data = client.option_history_eod(**params)
    if data.empty:
        return data

    required = {"symbol", "expiration", "strike", "right", "created", "last_trade", "close", "bid", "ask"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"ThetaData response is missing fields: {', '.join(sorted(missing))}")

    data["quote_date"] = pd.to_datetime(data["created"]).dt.normalize()
    data["expiration"] = pd.to_datetime(data["expiration"].astype(str), format="mixed")
    keep = (
        data["symbol"].eq("SPY")
        & data["expiration"].dt.weekday.isin([0, 4])
        & data["quote_date"].between(pd.Timestamp(start), pd.Timestamp(end))
        & data["expiration"].ge(data["quote_date"])
    )
    data = data.loc[keep].copy()
    data["expiration_weekday"] = data["expiration"].dt.day_name()
    if data.duplicated(CONTRACT_DAY).any():
        raise ValueError("ThetaData returned duplicate rows for a contract and session")
    return data


def main() -> None:
    today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=(today - pd.DateOffset(years=1)).date())
    parser.add_argument("--end", type=date.fromisoformat, default=today.date() - timedelta(days=1))
    parser.add_argument("--output", type=Path, default=Path("data/options/spy_mon_fri_eod.parquet"))
    parser.add_argument("--local-terminal", action="store_true", help="Use an authenticated Theta Terminal on localhost")
    args = parser.parse_args()
    if args.start > args.end or args.end >= today.date():
        parser.error("Use an inclusive start/end range ending before today in New York.")

    cache = args.output.parent / "spy_eod_chunks"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    client = None
    start = args.start
    while start <= args.end:
        end = min(start + timedelta(days=20), args.end)
        cached = cache / f"{start}_{end}.parquet"
        try:
            if cached.exists():
                frame = pd.read_parquet(cached)
            else:
                if client is None and not args.local_terminal:
                    if not os.environ.get("THETADATA_API_KEY") and not AUTH_FILE.is_file():
                        parser.exit(1, f"Set THETADATA_API_KEY or add it to {AUTH_FILE}.\n")
                    client = ThetaClient(dataframe_type="pandas", dotenv_path=str(AUTH_FILE))
                frame = fetch_chunk(client, start, end)
                if not frame.empty:
                    temp = cached.with_suffix(".tmp")
                    frame.to_parquet(temp, index=False)
                    temp.replace(cached)
                sleep(3.1)
        except (RuntimeError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        print(f"{start} to {end}: {len(frame):,} rows", flush=True)
        if not frame.empty:
            frames.append(frame)
        start = end + timedelta(days=1)

    if not frames:
        parser.exit(1, "No SPY option rows matched the date range and expiration filter.\n")
    result = pd.concat(frames, ignore_index=True).sort_values(CONTRACT_DAY)
    temp = args.output.with_suffix(".tmp")
    result.to_parquet(temp, index=False)
    temp.replace(args.output)
    print(f"Saved {len(result):,} rows across {result.quote_date.nunique()} sessions to {args.output}")


if __name__ == "__main__":
    main()

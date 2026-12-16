"""Prepare SPY wheel inputs from the December 15, 2026 research extracts."""

import json
from pathlib import Path

import pandas as pd

from rsi import calculate_rsi
from sma import calculate_sma


DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "wrds"
RAW = OUT / "raw"
START, END = "2021-12-15", "2026-12-14"
IVY_START, IVY_END = "2020-08-30", "2025-08-29"
THETA_START = "2025-12-15"
KEY = ["quote_date", "expiration", "right", "strike"]
GREEKS = ["delta", "gamma", "theta", "vega"]


def sessions():
    stock = pd.read_csv(RAW / "u0o4lieov1mmw1sk.csv", parse_dates=["date"]).set_index("date")
    div = pd.read_csv(RAW / "pk3ljoksy2t5wohj.csv", parse_dates=["ex_date"])
    if not (stock.secid.eq(109820).all() and stock.cfadj.eq(1).all()
            and div.secid.eq(109820).all() and div.cancel_flag.eq(0).all()
            and div.currency.eq("USD").all() and div.ex_date.isin(stock.index).all()):
        raise ValueError("Check SPY identifiers, splits and distributions")
    prices = stock[["open", "high", "low", "close", "volume"]].rename(columns=str.title)
    prices["Dividends"] = div.groupby("ex_date").amount.sum().reindex(prices.index, fill_value=0)
    prices["price_source"] = "IvyDB"
    extra = pd.read_parquet(DATA / "spy/daily_prices.parquet").set_index("Date").sort_index()
    extra = extra.loc[extra.index > pd.Timestamp(IVY_END)].loc[:END]
    if not (extra.Symbol.eq("SPY").all() and extra["Stock Splits"].eq(0).all()):
        raise ValueError("Unexpected ticker or split in SPY prices")
    extra = extra[["Open", "High", "Low", "Close", "Volume", "Dividends"]].copy()
    extra["price_source"] = "yfinance"
    prices = pd.concat([prices, extra], verify_integrity=True).sort_index()
    prices.index = prices.index.as_unit("ms").rename("quote_date")
    prices["Symbol"] = "SPY"
    # Reinvest at ex-date close; avoid splicing differently scaled vendor adjustments.
    factor = (1 + prices.Dividends / prices.Close).cumprod()
    for col in ("Close", "Open"):
        prices["Adj " + col] = prices[col] * factor / factor.iloc[-1]
    closes = prices["Adj Close"].to_frame("SPY")
    prices = prices.join(calculate_sma(closes, 75, 200).xs("SPY", level=1, axis=1))
    prices["RSI_7"] = calculate_rsi(closes, 7).SPY
    if prices.loc[IVY_START:].isna().any().any() or prices.index[-1] != pd.Timestamp(END):
        raise ValueError("Incomplete SPY history or indicator warm-up")
    return prices


def weekly(frame, source):
    for col in ("quote_date", "expiration"):
        frame[col] = pd.to_datetime(frame[col]).dt.as_unit("ms")
    days = (frame.expiration - frame.quote_date).dt.days
    keep = days.between(1, 14) & frame.expiration.dt.day_of_week.isin([0, 4])
    result = frame.loc[keep].copy()
    result["source"] = source
    result["days_to_expiry"] = days[keep].astype("int8")
    return result


def ivy_quotes():
    names = {"date": "quote_date", "exdate": "expiration", "strike_price": "strike",
             "cp_flag": "right", "best_bid": "bid", "best_offer": "ask", "ticker": "symbol"}
    cols = list(names) + ["contract_size", "ss_flag", "am_settlement", "volume",
                          "open_interest", "impl_volatility", "optionid"] + GREEKS
    pieces = []
    count = 0
    for raw in pd.read_csv(RAW / "oxd8euwdlgkl8ggk.csv.gz", usecols=cols, chunksize=200_000):
        count += len(raw)
        standard = raw.contract_size.eq(100) & raw.ss_flag.eq(0) & raw.am_settlement.eq(0)
        q = weekly(raw.loc[standard].rename(columns=names), "IvyDB")
        q["strike"] = q.strike / 1000
        q["right"] = q.right.map({"C": "CALL", "P": "PUT"})
        pieces.append(q.drop(columns=["ss_flag", "am_settlement", "contract_size"]))
    if count != 2_845_890:
        raise ValueError("WRDS row count differs from the export")
    result = pd.concat(pieces, ignore_index=True)
    result["bid_size"] = pd.NA
    return result


def archive_quotes(year):
    names = {"date": "quote_date", "type": "right", "implied_volatility": "impl_volatility"}
    cols = list(names) + ["symbol", "expiration", "strike", "bid", "ask", "bid_size",
                          "volume", "open_interest"] + GREEKS
    raw = pd.read_parquet(RAW / f"supplement_spy_{year}.parquet", columns=cols)
    q = weekly(raw.rename(columns=names), "Dubach")
    q["right"] = q.right.str.upper()
    return q.loc[q.quote_date.between(START, END)]


def save_sample(name, prices, quotes, rates):
    # Anchor adjusted prices and moving averages at this sample's final close.
    prices = prices.copy()
    scale = prices.Close.iloc[-1] / prices["Adj Close"].iloc[-1]
    for col in ("Adj Open", "Adj Close", "SMA_75", "SMA_200"):
        prices[col] *= scale
    q = quotes.sort_values(KEY, ignore_index=True)
    q["bid_size"] = q.bid_size.astype("Int64")
    if "optionid" in q:
        q["optionid"] = q.optionid.astype("Int64")
    if q.duplicated(KEY).any() or q[KEY].isna().any().any() or not q.symbol.eq("SPY").all():
        raise ValueError(f"{name}: invalid or duplicate contracts")
    if name == "sized" and q.bid_size.isna().any():
        raise ValueError("Missing size in sized sample")
    valid = q.bid.gt(0) & q.ask.ge(q.bid)
    if name == "sized":
        valid &= q.bid_size.gt(0)
    counts = q.loc[valid].groupby(["quote_date", "right"]).size().unstack(fill_value=0)
    if not counts.index.equals(prices.index) or not counts[["CALL", "PUT"]].gt(0).all().all():
        raise ValueError(f"{name}: missing call or put coverage")
    if not q.groupby("quote_date").source.nunique().eq(1).all():
        raise ValueError(f"{name}: mixed sources on a single day")
    daily = rates.set_index("effectiveDate").percentRate.reindex(
        prices.index, method="ffill", tolerance=pd.Timedelta(days=5))
    if daily.isna().any():
        raise ValueError(f"{name}: missing EFFR coverage")
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    prices.assign(effr_percent=daily).reset_index().to_parquet(folder / "spy_options_sessions.parquet")
    q.to_parquet(folder / "spy_mon_fri_eod.parquet", index=False, compression="zstd")
    summary = q.groupby("source").agg(first=("quote_date", "min"), last=("quote_date", "max"),
                                      sessions=("quote_date", "nunique"), quotes=("strike", "size"),
                                      with_size=("bid_size", "count"), with_delta=("delta", "count"))
    summary.to_csv(folder / "coverage.csv")
    print(name, len(prices), "sessions,", len(q), "quotes")
    print(summary.to_string())


def main():
    prices = sessions()
    raw = json.loads((RAW / "effr.json").read_text())["refRates"]
    rates = pd.DataFrame(raw)[["effectiveDate", "percentRate"]].sort_values("effectiveDate")
    rates["effectiveDate"] = pd.to_datetime(rates.effectiveDate)
    rates.to_parquet(OUT / "effr.parquet", index=False)
    ivy = ivy_quotes()
    save_sample("ivydb", prices.loc[IVY_START:IVY_END], ivy, rates)
    theta = weekly(pd.read_parquet(DATA / "options/spy_mon_fri_eod.parquet",
                   columns=KEY + ["symbol", "bid", "ask", "bid_size", "volume"]), "ThetaData")
    theta = theta.loc[theta.quote_date.between(THETA_START, END)]
    archive = pd.concat([archive_quotes(year) for year in range(2021, 2026)], ignore_index=True)
    # Two archive records on 2024-01-15 have no corresponding SPY trading session.
    archive = archive.loc[(archive.quote_date < THETA_START) & archive.quote_date.isin(prices.index)]
    rolling = [ivy.loc[ivy.quote_date >= START], archive.loc[archive.quote_date > IVY_END], theta]
    save_sample("rolling", prices.loc[START:END], pd.concat(rolling, ignore_index=True), rates)
    save_sample("sized", prices.loc[START:END], pd.concat([archive, theta], ignore_index=True), rates)


if __name__ == "__main__":
    main()

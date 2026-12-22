"""Compare SPY wheel risk screens on cached daily data. Run from the repo root."""

import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import NormalDist, median

import numpy as np
import pandas as pd

from spy_wheel import MULTIPLIER, WHEELS, funding, run_wheel

ROOT = Path("data/wrds")
OUT = ROOT / "risk_search"
CAPITAL = 1_000_000
FEE = 0.0005
DELTAS = (None, .10, .15, .20, .25, .30)
SPREADS = (None, 0, 2, 3, 5, 8)
MOVES = (None, .50, .75, 1, 1.25, 1.50, 2)
CDF = NormalDist().cdf


@dataclass(frozen=True)
class Rule:
    delta: float | None = None
    spread: float | None = None
    move: float | None = None
    original_otm: float | None = None
    strike_vol: float | None = None
    spread_vol: float | None = None

    @property
    def group(self):
        if self.original_otm is not None:
            return "original"
        active = [name for name in ("delta", "spread", "move") if getattr(self, name) is not None]
        return {0: "uncapped", 2: "pair", 3: "triple"}.get(len(active), "".join(active))

    @property
    def label(self):
        if self.original_otm is not None:
            return f"premium_otm{self.original_otm:.0%}"
        return "_".join(str(x) if x is not None else "off" for x in (self.delta, self.spread, self.move))


def implied(mid, strike, forward, discount, spot):
    """Black put inversion: total volatility over the contract and absolute spot delta."""
    price = mid / discount
    if not max(0, strike - forward) < price < strike:
        return math.nan, math.nan
    log_fk = math.log(forward / strike)
    lo, hi = 0., 12.
    for _ in range(36):
        v = (lo + hi) / 2
        d1 = log_fk / v + v / 2
        if strike * CDF(v - d1) - forward * CDF(-d1) < price:
            lo = v
        else:
            hi = v
    return v, discount * forward / spot * CDF(-d1)


def volatility(prices, history):
    # Chain log returns, not adjusted price levels normalized at different end dates.
    pre = np.log(history["Adj Close"]).diff().loc[lambda s: s.index <= prices.index[0]]
    returns = pd.concat([pre, np.log(prices["Adj Close"]).diff().iloc[1:]])
    rv = returns.rolling(20).std() * math.sqrt(252)
    return rv.loc[prices.index]


@dataclass
class Book:
    expiry: pd.Timestamp
    days: int
    spot: float
    iv: float
    rv: float
    puts: list
    calls: dict

    def order(self, rule, basis, cash, shares, fee):
        rv = self.rv if rule.spread_vol is None else rule.spread_vol
        strike_vol = self.iv if rule.strike_vol is None else rule.strike_vol
        if shares:
            n = shares // MULTIPLIER
            quote = self.calls.get(basis)
            if quote is None or quote[1] < n:
                return None, "no full-size call at assigned strike", None
            bid, size = quote
            strike, delta, distance = basis, None, None
        else:
            spread = 100 * (self.iv - rv)
            if rule.spread is not None and not spread >= rule.spread:
                return None, "IV minus forecast below threshold", self.expiry
            candidates = self.puts
            if rule.original_otm is not None:
                candidates = sorted(self.puts, key=lambda p: (abs(p[1] / p[0] - .0018), p[0]))
            for strike, bid, size, delta, distance in candidates:
                if rule.strike_vol is not None:
                    distance = (self.spot - strike) / (self.spot * strike_vol * math.sqrt(self.days / 365))
                if rule.original_otm is not None and strike > self.spot * (1 - rule.original_otm) + 1e-9:
                    continue
                if rule.delta is not None and not delta <= rule.delta:
                    continue
                if rule.move is not None and not distance >= rule.move:
                    continue
                n = math.floor(cash / (strike * MULTIPLIER * (1 + fee)))
                if 1 <= n <= size:
                    break
            else:
                skip = self.expiry if rule.original_otm is None else None
                return None, "no qualifying full-size put", skip
        return dict(expiration=self.expiry, days_to_expiry=self.days, strike=strike,
                    right="CALL" if shares else "PUT", bid=bid, bid_size=size, contracts=n,
                    estimated_abs_delta=delta, atm_iv=self.iv, rv_forecast=rv, strike_vol=strike_vol,
                    vrp_pp=100 * (self.iv - rv), distance_em=distance), None, None


def make_book(day, expiry, spot, rate, rv, quotes):
    days = (expiry - day).days
    time = days / 365
    disc = math.exp(-rate * time)
    mids, calls, puts = {}, {}, []
    for right, strike, bid, ask, size in quotes:
        if not ask >= bid > 0:
            continue
        mids[right, strike] = (bid + ask) / 2
        if size > 0:
            if right == "CALL":
                calls[strike] = bid, size
            elif strike < spot:
                puts.append((strike, bid, size))
    pairs = [k for right, k in mids if right == "PUT" and ("CALL", k) in mids]
    near = sorted(pairs, key=lambda k: abs(k - spot))[:5]
    forward = total = math.nan
    if near:
        forward = median(k + (mids["CALL", k] - mids["PUT", k]) / disc for k in near)
        atm = min(near, key=lambda k: abs(k - forward))
        total, _ = implied(mids["PUT", atm], atm, forward, disc, spot)
    ranked = []
    for strike, bid, size in puts:
        _, delta = implied(mids["PUT", strike], strike, forward, disc, spot)
        ranked.append((strike, bid, size, delta, (spot - strike) / (spot * total)))
    ranked.sort(key=lambda p: (-p[1] / p[0], p[0]))
    return Book(expiry, days, spot, total / math.sqrt(time), rv, ranked, calls)


def load_market():
    def sessions(folder):
        return pd.read_parquet(ROOT / folder / "spy_options_sessions.parquet").set_index("quote_date").sort_index()

    prices = sessions("sized")
    rv = volatility(prices, sessions("ivydb"))
    raw = pd.read_parquet(ROOT / "effr.parquet").set_index("effectiveDate").sort_index()
    raw.index = pd.to_datetime(raw.index)
    rates = raw.percentRate.reindex(prices.index - pd.Timedelta(days=1), method="ffill") / 100
    if rates.isna().any() or rv.isna().any():
        raise ValueError("Missing rate or RV warm-up")
    inputs = {d: (round(s, 2), r, v) for d, s, r, v in zip(prices.index, prices.Close, rates, rv, strict=True)}
    key = ["quote_date", "expiration", "right", "strike"]
    df = pd.read_parquet(ROOT / "sized/spy_mon_fri_eod.parquet", columns=key + ["bid", "ask", "bid_size"])
    if df.duplicated(key).any() or df.bid_size.isna().any() or set(df.quote_date) != set(prices.index):
        raise ValueError("Duplicate contracts, missing sizes or unmatched dates")
    return prices, inputs, df


def prepare():
    prices, inputs, df = load_market()
    books, marks = {}, {}
    for (day, expiry), chain in df.groupby(["quote_date", "expiration"], sort=True):
        weekday = expiry.weekday()
        if weekday not in WHEELS or not 1 <= (expiry - day).days <= 14:
            raise ValueError("Unexpected expiration")
        if expiry <= prices.index[-1] and expiry not in inputs:
            raise ValueError("Missing settlement date")
        # Only the nearest same-weekday expiry can be opened or held.
        if (day, weekday) in books:
            continue
        rows = list(chain[["right", "strike", "bid", "ask", "bid_size"]].itertuples(index=False, name=None))
        marks[day, expiry] = {(r, k): (b + a) / 2 for r, k, b, a, _ in rows if a > 0 and 0 <= b <= a}
        books[day, weekday] = make_book(day, expiry, *inputs[day], rows)
    return prices, books, marks


def simulate(rule, prices, books, marks, rates, borrowing):
    def select(day, weekday, basis, cash, shares, fee):
        book = books.get((day, weekday))
        if not book:
            return None, "no weekly expiration", None
        active = rule(day) if callable(rule) else rule
        return book.order(active, basis, cash, shares, fee)

    def mark(day, contract):
        expiry = contract["expiration"]
        return marks[day, expiry][contract["right"], contract["strike"]]

    runs = [run_wheel(prices, None, weekday, CAPITAL / 2, .0018, FEE, rates, borrowing,
                      select_trade=select, mark_trade=mark) for weekday in WHEELS]
    daily = pd.concat([d for d, _ in runs]).groupby("date").sum(numeric_only=True)
    events = pd.concat([e for _, e in runs], ignore_index=True).sort_values("date")
    values = daily.portfolio_value
    daily["daily_change"] = values.diff().fillna(values.iloc[0] - CAPITAL)
    daily["daily_return"] = values / values.shift(fill_value=CAPITAL) - 1
    daily["cumulative_return"] = values / CAPITAL - 1
    daily["drawdown"] = 1 - values / values.cummax().clip(lower=CAPITAL)
    settled = daily.settled_premium + daily.interest + daily.dividends - daily.fees
    # Both legs settle at the same strike, so realized share P&L before costs is zero.
    daily["realized_value"] = CAPITAL + settled.cumsum()
    excess = daily.daily_return - rates
    sharpe = math.sqrt(252) * excess.mean() / excess.std() if excess.std() > 1e-12 else math.nan
    metrics = dict(ending=values.iloc[-1], total_return=daily.cumulative_return.iloc[-1],
                   realized_return=daily.realized_value.iloc[-1] / CAPITAL - 1,
                   cagr=(values.iloc[-1] / CAPITAL) ** (365.25 / (values.index[-1] - values.index[0]).days) - 1,
                   sharpe=sharpe, max_drawdown=daily.drawdown.max(),
                   puts=int(((events.event == "sold") & (events.shares_after == 0)).sum()),
                   assignments=int((events.event == "assigned").sum()), interest=daily.interest.sum(),
                   cash_return=(1 + rates).prod() - 1)
    return metrics, daily, events


def select_rules(grid):
    # Require approximately 20 put sales/year across the two sleeves.
    active = (grid.train_puts >= 60) & (grid.validation_puts >= 20)
    score = grid[["train_sharpe", "validation_sharpe"]].min(axis=1, skipna=False)
    grid["score"] = score.where(active)
    ranked = grid.dropna(subset=["score"]).sort_values(
        ["score", "train_max_drawdown", "label"], ascending=[False, True, True])
    winners = {}
    for group in ["delta", "spread", "move", "pair", "triple"]:
        choices = ranked[ranked.group == group]
        if not choices.empty:
            winners[group] = choices.label.iloc[0]
    if "triple" not in winners:
        raise ValueError("No three-rule candidate passed the activity screen")
    return winners


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, books, marks = prepare()
    rules = [Rule(d, s, m) for d, s, m in product(DELTAS, SPREADS, MOVES)]
    rules += [Rule(original_otm=otm) for otm in (0, .02, .04)]
    periods = {"train": p.loc["2022":"2024"], "validation": p.loc["2025"],
               "test": p.loc["2026"], "five_year": p}
    inputs = {period: (frame, books, marks, *funding(frame.index, 50, ROOT / "effr.parquet"))
              for period, frame in periods.items()}
    print(f"Screening {len(rules)} settings on training and validation", flush=True)
    rows = []
    for rule in rules:
        row = dict(label=rule.label, group=rule.group, delta_cap=rule.delta,
                   vrp_min_pp=rule.spread, min_expected_moves=rule.move, legacy_otm=rule.original_otm)
        for period in ("train", "validation"):
            result, _, _ = simulate(rule, *inputs[period])
            row.update({f"{period}_{key}": v for key, v in result.items()})
        rows.append(row)
    grid = pd.DataFrame(rows)
    winners = select_rules(grid)
    grid["selected"] = grid.label.isin(winners.values())
    grid.sort_values("score", ascending=False).to_csv(OUT / "search.csv", index=False)
    print("Frozen selection:", winners, flush=True)

    # Report the whole grid for sensitivity analysis without re-selecting on test data.
    comparisons, sensitivity = [], []
    for rule in rules:
        finalist = rule.label in winners.values() or rule.group in ("original", "uncapped")
        for period in ("test", "five_year"):
            result, daily, events = simulate(rule, *inputs[period])
            summary = dict(period=period, group=rule.group, label=rule.label, **result)
            sensitivity.append(summary)
            if finalist:
                comparisons.append(summary)
                daily.to_parquet(OUT / f"{period}_{rule.label}_daily.parquet")
                events.to_parquet(OUT / f"{period}_{rule.label}_events.parquet", index=False)
    details = pd.DataFrame(sensitivity).drop(columns="group").set_index(["label", "period"]).unstack()
    details.columns = [f"{period}_{metric}" for metric, period in details.columns]
    complete = grid.join(details, on="label", validate="one_to_one")
    complete.sort_values("score", ascending=False).to_csv(OUT / "all_thresholds.csv", index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(OUT / "comparison.csv", index=False)
    print(comparison.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

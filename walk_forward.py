"""Quarterly SPY wheel recalibration, with next-session execution and continuous sleeves."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
import pandas as pd

from spy_benchmarks import simulate as simulate_equity
from spy_wheel import WHEELS, funding
from wheel_search import (
    CAPITAL, DELTAS, FEE, MOVES, ROOT, SPREADS, Book, Rule, load_market, make_book, simulate,
)


OUT = ROOT / "walk_forward"
GRID = tuple(Rule(*values) for values in product(DELTAS[1:], SPREADS[1:], MOVES[1:]))
MIN_SALES = 20


@dataclass
class DelayedBook:
    signal_date: pd.Timestamp
    trade_date: pd.Timestamp
    signal: Book
    spot: float
    bids: dict

    def order(self, rule, basis, cash, shares, fee):
        # A covered call is predetermined by assignment, even if yesterday had no bid.
        if shares:
            order = dict(right="CALL", strike=basis, contracts=shares // 100,
                         expiration=self.signal.expiry)
        else:
            if rule is None:
                return None, "cash fallback", self.signal.expiry
            order, reason, skip = self.signal.order(rule, basis, cash, shares, fee)
            if order is None:
                return None, reason, skip
            order["signal_bid"] = order["bid"]
            if order["strike"] >= self.spot:
                return None, "put no longer OTM", self.signal.expiry

        quote = self.bids.get((order["right"], order["strike"]))
        if not quote or quote[1] < order["contracts"]:
            return None, "insufficient execution bid", None if shares else self.signal.expiry
        order.update(bid=quote[0], bid_size=quote[1], signal_date=self.signal_date,
                     signal_spot=self.signal.spot, entry_date=self.trade_date,
                     days_to_expiry=(self.signal.expiry - self.trade_date).days,
                     entry_rule=rule.label if rule is not None else "cash")
        return order, None, None


def prepare_replay(prices, inputs, quotes):
    # Only the next session's calendar date (not prices or liquidity) is needed
    # to avoid selecting a contract expiring on the intended execution date.
    following = dict(zip(prices.index[:-1], prices.index[1:]))
    books, marks = {}, {}
    for (day, expiry), frame in quotes.groupby(["quote_date", "expiration"], sort=True):
        weekday = expiry.weekday()
        if weekday not in WHEELS or not 1 <= (expiry - day).days <= 14:
            raise ValueError("Unexpected option expiration")
        if expiry <= prices.index[-1] and expiry not in inputs:
            raise ValueError(f"No settlement price for {expiry}")
        rows = list(frame[["right", "strike", "bid", "ask", "bid_size"]].itertuples(index=False, name=None))
        marks[day, expiry] = {(r, k): (b + a) / 2 for r, k, b, a, _ in rows if a > 0 and 0 <= b <= a}
        pending = books.get((day, weekday))
        if pending and pending.signal.expiry == expiry:
            pending.bids = {(r, k): (b, size) for r, k, b, a, size in rows if a >= b > 0 and size > 0}
        trade = following.get(day)
        if trade is not None and expiry > trade and (trade, weekday) not in books:
            signal = make_book(day, expiry, *inputs[day], rows)
            books[trade, weekday] = DelayedBook(day, trade, signal, inputs[trade][0], {})
    return books, marks


def quarter_windows(prices):
    for quarter in prices.index.to_period("Q").unique():
        start = quarter.start_time
        left = start - pd.DateOffset(years=2)
        if left < prices.index[0]:
            continue
        history = prices.loc[(prices.index >= left) & (prices.index < start)]
        live = prices.index[(prices.index >= start) & (prices.index < (quarter + 1).start_time)]
        yield quarter, history, live


def inputs_for(prices, books, marks):
    rates, borrowing = funding(prices.index, 50, ROOT / "effr.parquet")
    return prices, books, marks, rates, borrowing


def score_window(daily, events, rates, midpoint):
    sales = events.loc[(events.event == "sold") & (events.shares_after == 0), "date"]
    excess = daily.daily_return - rates
    result = {"drawdown": daily.drawdown.max(), "return": daily.cumulative_return.iloc[-1]}
    for i, part in enumerate((excess[excess.index < midpoint], excess[excess.index >= midpoint]), 1):
        result[f"puts_{i}"] = int(sales.isin(part.index).sum())
        sd = part.std()
        result[f"sharpe_{i}"] = math.sqrt(252) * part.mean() / sd if sd > 1e-12 else np.nan
    scores = [result["sharpe_1"], result["sharpe_2"]]
    eligible = min(result["puts_1"], result["puts_2"]) >= MIN_SALES and np.isfinite(scores).all()
    result["score"] = min(scores) if eligible else np.nan
    return result


def fit(quarter, history, books, marks, candidates=GRID):
    if history.index[-1] >= quarter.start_time:
        raise ValueError("Optimization cannot see the trading quarter")
    args = inputs_for(history, books, marks)
    midpoint = quarter.start_time - pd.DateOffset(years=1)
    rows = []
    for rule in candidates:
        _, daily, events = simulate(rule, *args)
        rows.append(dict(quarter=str(quarter), label=rule.label,
                         **score_window(daily, events, args[3], midpoint)))
    return pd.DataFrame(rows).sort_values(["score", "drawdown", "label"], ascending=[False, True, True])


def calibrate(prices, books, marks):
    rules = {r.label: r for r in GRID}
    active = None
    schedule, selections, trials = {}, [], []
    for quarter, history, live in quarter_windows(prices):
        grid = fit(quarter, history, books, marks)
        trials.append(grid)
        best = grid.iloc[0]
        fallback = pd.isna(best.score)
        if not fallback:
            active = rules[best.label]
        schedule.update(dict.fromkeys(live, active))
        row = dict(quarter=str(quarter), fit_start=history.index[0], fit_end=history.index[-1],
                   first_session=live[0], last_session=live[-1], eligible=grid.score.count(),
                   fallback=fallback, score=best.score, label=active.label if active else "cash",
                   delta_cap=active.delta if active else None, vrp_min_pp=active.spread if active else None,
                   min_moves=active.move if active else None)
        selections.append(row)
        print(quarter, row["label"], f"eligible={row['eligible']} score={best.score:.3f}", flush=True)
    if not schedule:
        raise ValueError("Not enough history for a two-year fit and a forward quarter")
    return schedule, pd.DataFrame(selections), pd.concat(trials, ignore_index=True)


def quarterly_report(daily, events):
    records = []
    previous = CAPITAL
    for quarter, block in daily.groupby(daily.index.to_period("Q")):
        trades = events[events.date.dt.to_period("Q") == quarter]
        end = block.portfolio_value.iloc[-1]
        records.append(dict(quarter=str(quarter), starting=previous, ending=end,
                            quarterly_return=end / previous - 1,
                            puts=((trades.event == "sold") & (trades.shares_after == 0)).sum(),
                            assignments=(trades.event == "assigned").sum(),
                            called_away=(trades.event == "called_away").sum(),
                            ending_shares=block.shares.iloc[-1],
                            ending_liability=block.option_liability.iloc[-1]))
        previous = end
    return pd.DataFrame(records)


def main():
    prices, inputs, quotes = load_market()
    books, marks = prepare_replay(prices, inputs, quotes)
    schedule, selections, trials = calibrate(prices, books, marks)
    live = prices.loc[list(schedule)]
    args = inputs_for(live, books, marks)
    OUT.mkdir(exist_ok=True, parents=True)
    trials.to_csv(OUT / "training_grid.csv", index=False)
    comparison = []
    # Run each sleeve once, never resetting it or its outstanding orders at quarter boundaries.
    for name, policy in [("walk_forward", schedule.__getitem__), ("first_fit", schedule[live.index[0]]),
                         ("legacy_4pct", Rule(original_otm=.04))]:
        metrics, daily, events = simulate(policy, *args)
        comparison.append(dict(strategy=name, **metrics))
        quarterly = quarterly_report(daily, events)
        if name == "walk_forward":
            quarterly = selections.merge(quarterly, on="quarter", validate="one_to_one")
            daily["rule"] = [r.label if r else "cash" for r in schedule.values()]
        quarterly.to_csv(OUT / f"{name}_quarters.csv", index=False)
        daily.to_parquet(OUT / f"{name}_daily.parquet")
        events.to_parquet(OUT / f"{name}_events.parquet", index=False)

    rates = args[3]
    equity, _ = simulate_equity(live, None, "buy_hold", CAPITAL, 1, FEE, rates)
    paths = {"buy_hold": pd.DataFrame(equity).set_index("date").portfolio_value,
             "cash": CAPITAL * (1 + rates).cumprod()}
    for name, path in paths.items():
        excess = path / path.shift(fill_value=CAPITAL) - 1 - rates
        comparison.append(dict(strategy=name, ending=path.iloc[-1], total_return=path.iloc[-1] / CAPITAL - 1,
                               max_drawdown=(1 - path / path.cummax().clip(lower=CAPITAL)).max(),
                               sharpe=math.sqrt(252) * excess.mean() / excess.std() if name != "cash" else np.nan))
    result = pd.DataFrame(comparison)
    result.to_csv(OUT / "comparison.csv", index=False)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

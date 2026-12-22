"""Two independent cash-secured SPY wheels, with daily marks and funded benchmarks."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from spy_benchmarks import signals, simulate


SPY = Path("data/spy")
MULTIPLIER = 100
WHEELS = {0: "Monday", 4: "Friday"}


def funding(dates, margin_bps, rate_file=None):
    """Realized overnight interest from each previous close through today's open."""
    raw = pd.read_parquet(rate_file or SPY / "effr.parquet")
    raw.index = pd.to_datetime(raw["effectiveDate"])
    calendar = pd.date_range(dates[0], dates[-1])
    rates = raw["percentRate"].sort_index().reindex(calendar, method="ffill") / 100
    if rates.isna().any() or raw.index.max() < dates[-2]:
        raise ValueError("EFFR history does not cover the simulation")
    # ACT/360, carrying the last published effective rate across non-business days.
    accrued = (rates / 360).cumsum().shift(fill_value=0).reindex(dates)
    cash_returns = accrued.diff().fillna(0)
    days = dates.to_series().diff().dt.days.fillna(0)
    return cash_returns, cash_returns + days * margin_bps / 10_000 / 360


def load_chains(dates):
    cols = ["quote_date", "expiration", "strike", "right", "bid", "ask", "bid_size"]
    options = pd.read_parquet("data/options/spy_mon_fri_eod.parquet", columns=cols)
    dte = (options.expiration - options.quote_date).dt.days
    options = options.loc[dte.between(1, 14)]
    if not pd.DatetimeIndex(options.quote_date.unique()).sort_values().equals(dates):
        raise ValueError("SPY prices and option sessions do not match")
    if options.duplicated(["quote_date", "expiration", "right", "strike"]).any():
        raise ValueError("Duplicate SPY contract quotes")
    return {day: chain.set_index(["expiration", "right", "strike"]).sort_index()
            for day, chain in options.groupby("quote_date")}


def estimate_deltas(chain, expiry, puts, spot, discount):
    """Estimate absolute spot deltas from mids under a European pricing approximation."""
    quotes = chain.loc[expiry]
    valid = quotes[(quotes.bid > 0) & (quotes.ask >= quotes.bid)]
    mids = ((valid.bid + valid.ask) / 2).unstack("right").dropna()
    if mids.empty or not {"CALL", "PUT"}.issubset(mids):
        return pd.Series(dtype=float)
    # Infer carry from five nearby call/put pairs, including expected dividends.
    near = mids.iloc[np.argsort(abs(mids.index - spot))[:5]]
    forward = np.median(near.index + (near.CALL - near.PUT) / discount)
    cdf = NormalDist().cdf
    deltas = {}
    for strike, bid, ask in puts[["bid", "ask"]].itertuples(name=None):
        price = (bid + ask) / (2 * discount)
        if not max(0, strike - forward) < price < strike:
            continue
        # Bisect on total volatility (sigma * sqrt(time)) for this strike.
        lo, hi = 0.0, 12.0
        log_fk = math.log(forward / strike)
        for _ in range(45):
            vol = (lo + hi) / 2
            d1 = log_fk / vol + vol / 2
            if strike * cdf(vol - d1) - forward * cdf(-d1) < price:
                lo = vol
            else:
                hi = vol
        deltas[strike] = discount * forward / spot * cdf(-d1)
    return pd.Series(deltas, dtype=float)


def choose(chain, day, weekday, spot, basis, target, cash, shares, fee, min_otm=0.04,
           rule="distance", rate=0.0):
    expiries = chain.index.get_level_values("expiration").unique()
    eligible = expiries[expiries.day_of_week == weekday]
    if eligible.empty:
        return None, "no weekly expiration"
    expiry = eligible.min()
    right = "CALL" if shares else "PUT"
    delta = None
    quotes = chain.loc[(expiry, right)]
    quotes = quotes[(quotes.bid > 0) & (quotes.ask >= quotes.bid) & (quotes.bid_size > 0)]
    if shares:
        strike = basis
        contracts = shares // MULTIPLIER
        if basis not in quotes.index or quotes.at[basis, "bid_size"] < contracts:
            return None, "no full-size bid at assigned strike"
    else:
        quotes = quotes[(quotes.index < spot) & (quotes.index <= spot * (1 - min_otm) + 1e-9)]
        sizes = np.floor(cash / (MULTIPLIER * quotes.index * (1 + fee)))
        quotes = quotes[(sizes >= 1) & (sizes <= quotes.bid_size)]
        if quotes.empty:
            return None, "no affordable OTM put with full-size bid"
        yields = quotes.bid / quotes.index
        if rule == "delta":
            discount = math.exp(-rate * (expiry - day).days / 365)
            deltas = estimate_deltas(chain, expiry, quotes, spot, discount)
            eligible = deltas[deltas.between(0.15, 0.20)]
            if eligible.empty:
                return None, "no eligible delta"
            strike = float((eligible - 0.175).abs().idxmin())
            delta = float(eligible.at[strike])
        else:
            if rule == "hybrid":
                yields = yields[yields >= target - 1e-12]
                if yields.empty:
                    return None, "premium below minimum"
            strike = float((yields - target).abs().idxmin())
        contracts = math.floor(cash / (MULTIPLIER * strike * (1 + fee)))
    return {
        "expiration": expiry, "right": right, "strike": strike, "contracts": contracts,
        "bid": float(quotes.at[strike, "bid"]), "bid_size": int(quotes.at[strike, "bid_size"]),
        "days_to_expiry": (expiry - day).days, "estimated_abs_delta": delta,
    }, None


def run_wheel(prices, chains, weekday, initial, target, fee, rates, borrowing,
              min_otm=0.04, realized_only=False, rule="distance", known_rates=None,
              select_trade=None, mark_trade=None):
    cash = previous = initial
    shares = 0
    basis = contract = None
    started = False
    skip_through = None
    daily, events = [], []
    sessions = prices[["Close", "Dividends"]].itertuples(name=None)
    for (day, close, distribution), lend, borrow in zip(
            sessions, rates.loc[prices.index], borrowing.loc[prices.index], strict=True):
        spot = round(close, 2)
        interest = cash * (lend if cash >= 0 else borrow)
        dividend = shares * distribution
        cash += interest + dividend
        premium = costs = settled_premium = 0.0
        if contract and day == contract["expiration"]:
            settled_premium = contract["bid"] * MULTIPLIER * contract["contracts"]
            # Determine exercise from the unadjusted ETF close, rounded to cents.
            strike = contract["strike"]
            put = contract["right"] == "PUT"
            exercised = spot < strike if put else spot > strike
            event = "expired"
            if exercised:
                quantity = contract["contracts"] * MULTIPLIER
                amount = quantity * strike
                costs = amount * fee
                cash += (-amount if put else amount) - costs
                shares += quantity if put else -quantity
                basis = strike if put else None
                event = "assigned" if put else "called_away"
            events.append({"date": day, "event": event, **contract, "spot": spot,
                           "fee": costs, "cash_after": cash, "shares_after": shares})
            contract = None
        elif (contract is None and (started or day.weekday() == weekday)
              and (skip_through is None or day > skip_through)):
            started = True
            if select_trade is not None:
                contract, reason, skip_through = select_trade(day, weekday, basis, cash, shares, fee)
            else:
                contract, reason = choose(chains[day], day, weekday, spot, basis, target,
                                          cash, shares, fee, min_otm, rule,
                                          known_rates.at[day] if known_rates is not None else 0.0)
            if contract:
                premium = contract["bid"] * MULTIPLIER * contract["contracts"]
                cash += premium
                events.append({"date": day, "event": "sold", **contract, "premium": premium,
                               "spot": spot, "cash_after": cash, "shares_after": shares})
            else:
                # A failed put screen skips this cycle. Retry uncovered shares daily.
                if select_trade is None and not shares and rule in ("hybrid", "delta"):
                    expiries = chains[day].index.get_level_values("expiration")
                    skip_through = min(expiries[expiries.day_of_week == weekday], default=day)
                events.append({"date": day, "event": "skipped", "reason": reason,
                               "spot": spot, "strike": basis, "cash_after": cash, "shares_after": shares,
                               "skipped_expiration": skip_through if not shares else None})

        liability = 0.0
        if contract and realized_only:
            # Offset the premium received in cash until the short option settles.
            liability = contract["bid"] * MULTIPLIER * contract["contracts"]
        elif contract and mark_trade is not None:
            liability = mark_trade(day, contract) * MULTIPLIER * contract["contracts"]
        elif contract:
            key = (contract["expiration"], contract["right"], contract["strike"])
            quote = chains[day].loc[key]
            if not (quote.ask > 0 and 0 <= quote.bid <= quote.ask):
                raise ValueError(f"Unusable closing mark on {day} for {key}")
            liability = (quote.bid + quote.ask) / 2 * MULTIPLIER * contract["contracts"]
        stock_value = shares * (basis or 0) if realized_only else shares * spot
        value = cash + stock_value - liability
        daily.append({
            "date": day, "wheel": WHEELS[weekday], "cash": cash, "shares": shares,
            "stock_value": stock_value, "option_liability": liability, "interest": interest,
            "settled_premium": settled_premium,
            "dividends": dividend, "premium": premium, "fees": costs,
            "portfolio_value": value, "daily_change": value - previous,
            "daily_return": value / previous - 1, "cumulative_return": value / initial - 1,
        })
        previous = value
    return pd.DataFrame(daily), pd.DataFrame(events).assign(wheel=WHEELS[weekday])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument("--premium-pct", type=float, default=0.18)
    parser.add_argument("--rule", choices=["distance", "delta", "hybrid"], default="distance")
    parser.add_argument("--min-otm-pct", type=float, help="Minimum put discount to SPY")
    parser.add_argument("--realized-only", action="store_true", help="Wheel only, shares at cost and premiums deferred to settlement")
    parser.add_argument("--cost-bps", type=float, default=5, help="Equity transfer costs")
    parser.add_argument("--margin-bps", type=float, default=50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.min_otm_pct is None:
        args.min_otm_pct = {"distance": 4, "hybrid": 2, "delta": 0}[args.rule]
    if not (0 < args.capital < math.inf and 0 < args.premium_pct < 100
            and 0 <= args.min_otm_pct < 100 and 0 <= args.cost_bps < 10000 and 0 <= args.margin_bps < math.inf):
        parser.error("Invalid capital, premium target, OTM percentage or costs")
    if args.output is None:
        mode = "realized" if args.realized_only else "marked"
        prefix = "wheel" if args.rule == "distance" else f"wheel_{args.rule}"
        args.output = SPY / f"{prefix}_{args.min_otm_pct:g}pct_{mode}"
    prices = pd.read_parquet(SPY / "spy_options_sessions.parquet").set_index("quote_date").sort_index()
    if (not prices.index.is_unique or prices["Stock Splits"].ne(0).any()
            or prices[["Close", "Dividends"]].isna().any().any()):
        raise ValueError("Check for missing equity data, duplicate dates or contract adjustments")
    rates, borrowing = funding(prices.index, args.margin_bps)
    known_rates = None
    if args.rule == "delta":
        raw = pd.read_parquet(SPY / "effr.parquet")
        raw.index = pd.to_datetime(raw.effectiveDate)
        # Today's effective rate is released on the following business day.
        prior = prices.index - pd.Timedelta(days=1)
        known_rates = raw.percentRate.sort_index().reindex(prior, method="ffill") / 100
        known_rates.index = prices.index
    chains = load_chains(prices.index)
    fee = args.cost_bps / 10_000
    runs = [run_wheel(prices, chains, weekday, args.capital / 2,
                      args.premium_pct / 100, fee, rates, borrowing,
                      args.min_otm_pct / 100, args.realized_only, args.rule, known_rates)
            for weekday in WHEELS]
    sleeves = pd.concat([daily for daily, _ in runs], ignore_index=True)
    events = pd.concat([log for _, log in runs], ignore_index=True).sort_values("date")
    columns = ["cash", "stock_value", "option_liability", "portfolio_value", "interest",
               "premium", "settled_premium", "dividends", "fees"]
    wheel = sleeves.groupby("date")[columns].sum()
    wheel["position_value"] = wheel.stock_value - wheel.option_liability
    previous = wheel.portfolio_value.shift(fill_value=args.capital)
    wheel["daily_change"] = wheel.portfolio_value - previous
    wheel["daily_return"] = wheel.daily_change / previous
    wheel["cumulative_return"] = wheel.portfolio_value / args.capital - 1
    wheel["strategy"] = "wheel"
    histories = [wheel.reset_index()]
    if not args.realized_only:
        triggers = signals(prices, 0.01)
        for strategy in ("dip_dca", "rsi_sma", "buy_hold"):
            history, _ = simulate(prices, triggers, strategy, args.capital, 20, fee, rates)
            histories.append(pd.DataFrame(history))

    summary = {}
    for frame in histories:
        values = frame.portfolio_value
        peak = values.cummax().clip(lower=args.capital)
        summary[frame.strategy.iloc[0]] = {
            "starting_capital": args.capital, "ending_value": values.iloc[-1],
            "return": values.iloc[-1] / args.capital - 1,
            "net_interest": frame.interest.sum(),
        }
        if not args.realized_only:
            summary[frame.strategy.iloc[0]]["max_drawdown"] = (1 - values / peak).max()
    puts = events[(events.event == "sold") & (events.shares_after == 0)]
    report = {
        "first_session": str(prices.index[0].date()), "last_session": str(prices.index[-1].date()),
        "rule": args.rule, "premium_pct": args.premium_pct if args.rule != "delta" else None,
        "estimated_abs_delta_range": [0.15, 0.20] if args.rule == "delta" else None,
        "puts_sold": len(puts), "equity_cost_bps": args.cost_bps,
        "margin_spread_bps": args.margin_bps, "gross_premiums": wheel.premium.sum(),
        "cash_funding": "New York Fed EFFR, ACT/360 on prior closing cash, compounded each session",
        "execution": "Sell at full-size EOD bid, exercise at expiration only",
        "min_put_otm_pct": args.min_otm_pct, "settled_premiums": wheel.settled_premium.sum(),
        "accounting": ("Realized only: shares at cost, premiums at settlement" if args.realized_only
                       else "Shares at close, options at midpoint"),
        "schedule": "Monday and Friday expiries, next-session re-entry, same weekday after holidays",
        "ending_cash": wheel.cash.iloc[-1], "ending_shares": int(sleeves.groupby("wheel").tail(1).shares.sum()),
        "ending_option_liability": wheel.option_liability.iloc[-1],
        "dividends": wheel.dividends.sum(), "equity_costs": wheel.fees.sum(),
        "events": events.event.value_counts().to_dict(), "strategies": summary,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    sleeves.to_parquet(args.output / "sleeves.parquet", index=False)
    events.to_parquet(args.output / "events.parquet", index=False)
    pd.concat(histories, ignore_index=True).to_parquet(args.output / "daily.parquet", index=False)
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()

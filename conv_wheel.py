"""Replay quarterly SPY volatility forecasts against matched wheel and equity controls."""

from dataclasses import replace
import math

import numpy as np
import pandas as pd

from conv_volatility import OUT, evaluate, forecast_quarters, predict, preview, spy_returns
from spy_benchmarks import signals, simulate as simulate_equity
from walk_forward import GRID, inputs_for, prepare_replay, quarterly_report
from wheel_search import CAPITAL, FEE, ROOT, Rule, load_market, simulate


def policies(schedule, forecasts, dates, models=("conv",)):
    rules = {rule.label: rule for rule in GRID}
    table = schedule.merge(forecasts, on="quarter", validate="one_to_one", how="left")
    by_day = {}
    for row in table.itertuples():
        q = pd.Period(row.quarter, freq="Q")
        if (row.fit_end >= q.start_time or row.as_of != row.fit_end or row.last_label > row.as_of
                or not np.isfinite(row.prior_vol)):
            raise ValueError(f"Unknown or future information in {q}")
        days = dates[dates.to_period("Q") == q]
        if not len(days) or days[0] != row.first_session or days[-1] != row.last_session:
            raise ValueError(f"Stale walk-forward schedule in {q}")
        base = rules[row.label]
        variants = {
            "walk_forward": base,
            "prior_quarter_strike": replace(base, strike_vol=row.prior_vol),
        }
        for model in models:
            vol = getattr(row, f"{model}_vol")
            if not np.isfinite(vol) or vol <= 0:
                raise ValueError(f"Invalid {model} forecast in {q}")
            variants[f"{model}_strike"] = replace(base, strike_vol=vol)
            variants[f"{model}_strike_vrp"] = replace(base, strike_vol=vol, spread_vol=vol)
        by_day.update(dict.fromkeys(days, variants))
    if set(by_day) != set(dates):
        raise ValueError("Missing forward quarter")
    return {name: {d: by_day[d][name] for d in dates} for name in by_day[dates[0]]}


def performance(values, rates):
    if not values.index.equals(rates.index) or not np.isfinite(values).all():
        raise ValueError("Benchmarks must use the same trading dates")
    excess = values / values.shift(fill_value=CAPITAL) - 1 - rates
    sharpe = math.sqrt(252) * excess.mean() / excess.std() if excess.std() > 1e-12 else np.nan
    return dict(ending=values.iloc[-1], total_return=values.iloc[-1] / CAPITAL - 1,
                sharpe=sharpe, max_drawdown=(1 - values / values.cummax().clip(lower=CAPITAL)).max())


def main(predictor=predict, models=("conv",), out=OUT):
    cache = ROOT / "walk_forward"
    schedule = pd.read_csv(cache / "walk_forward_quarters.csv",
                           usecols=["quarter", "fit_end", "first_session", "last_session", "label"],
                           parse_dates=["fit_end", "first_session", "last_session"])
    prices, inputs, quotes = load_market()
    live = prices.loc[schedule.first_session.min():]
    returns = spy_returns(prices)
    forecasts = forecast_quarters(returns, live.index.to_period("Q").unique(), predictor)
    variants = policies(schedule, forecasts, live.index, models)
    out.mkdir(exist_ok=True, parents=True)
    scored, errors = evaluate(returns, forecasts, models)
    scored.to_csv(out / "forecasts.csv", index=False)
    errors.to_csv(out / "forecast_errors.csv", index=False)
    print(errors.to_string(index=False), flush=True)
    upcoming = preview(returns, predictor)
    pd.DataFrame([upcoming]).to_csv(out / "next_quarter.csv", index=False)
    print("Provisional forecast:", upcoming, flush=True)
    run_backtests(prices, live, inputs, quotes, variants, out)


def run_backtests(prices, live, inputs, quotes, variants, out):
    cache = ROOT / "walk_forward"
    # Include the last pre-test close for the first available strike signal.
    start = prices.index[prices.index.get_loc(live.index[0]) - 1]
    books, marks = prepare_replay(prices.loc[start:], inputs, quotes.loc[quotes.quote_date >= start])
    args = inputs_for(live, books, marks)
    rates = args[3]
    paths, rows = {}, []
    strategies = {name: daily.__getitem__ for name, daily in variants.items()}
    strategies["first_fit"] = variants["walk_forward"][live.index[0]]
    strategies["legacy_4pct"] = Rule(original_otm=.04)
    for name, policy in strategies.items():
        metrics, daily, events = simulate(policy, *args)
        paths[name] = daily.portfolio_value
        if name in ("walk_forward", "first_fit", "legacy_4pct"):
            control = pd.read_parquet(cache / f"{name}_daily.parquet")
            pd.testing.assert_series_equal(daily.portfolio_value, control.portfolio_value,
                                           rtol=1e-10, atol=1e-6)
        rows.append(dict(strategy=name, **performance(paths[name], rates),
                         **{key: metrics[key] for key in ("puts", "assignments", "interest", "realized_return")}))
        events.to_parquet(out / f"{name}_events.parquet", index=False)
        daily.to_parquet(out / f"{name}_daily.parquet")
        quarters = quarterly_report(daily, events)
        quarters.to_csv(out / f"{name}_quarters.csv", index=False)

    triggers = signals(live, .01)
    for name in ("buy_hold", "dip_dca", "rsi_sma"):
        daily, trades = simulate_equity(live, triggers, name, CAPITAL, 20, FEE, rates)
        paths[name] = pd.DataFrame(daily).set_index("date").portfolio_value
        rows.append(dict(strategy=name, **performance(paths[name], rates), stock_trades=len(trades)))
    paths["cash"] = CAPITAL * (1 + rates).cumprod()
    rows.append(dict(strategy="cash", **performance(paths["cash"], rates)))
    pd.DataFrame(paths).to_parquet(out / "portfolio_values.parquet")
    comparison = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    comparison.to_csv(out / "comparison.csv", index=False)
    print(comparison.round(6).to_string(index=False))
    return comparison


if __name__ == "__main__":
    main()

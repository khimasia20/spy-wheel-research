"""Reconcile local backtests and publish only aggregate research results."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path("data/wrds")
OUT = Path("docs/results")
CAPITAL = 1_000_000
MODELS = ("conv", "garch", "har", "xgb")


def portfolios(folder):
    values = pd.read_parquet(folder / "portfolio_values.parquet")
    summary = pd.read_csv(folder / "comparison.csv").set_index("strategy")
    if (not values.index.is_unique or not values.index.is_monotonic_increasing
            or not np.isfinite(values).all().all() or set(values) != set(summary.index)):
        raise ValueError("Expected a complete aligned set of portfolio values")
    excess = (values / values.shift(fill_value=CAPITAL) - 1)
    excess = excess.sub(excess.cash, axis=0)
    sd = excess.std()
    computed = pd.DataFrame({
        "ending": values.iloc[-1],
        "total_return": values.iloc[-1] / CAPITAL - 1,
        "max_drawdown": (1 - values / values.cummax().clip(lower=CAPITAL)).max(),
        "sharpe": np.sqrt(252) * excess.mean() / sd.where(sd > 1e-12),
    })
    np.testing.assert_allclose(computed, summary.loc[computed.index, computed.columns],
                               rtol=1e-8, atol=1e-9, equal_nan=True)
    for strategy in summary.index[summary.puts.notna()]:
        events = pd.read_parquet(folder / f"{strategy}_events.parquet")
        sold = events.loc[events.event.eq("sold")]
        if not (sold.date.map(values.index.to_series().shift()).eq(sold.signal_date).all()
                and (sold.contracts <= sold.bid_size).all()
                and sold.right.eq("PUT").sum() == summary.at[strategy, "puts"]
                and events.event.eq("assigned").sum() == summary.at[strategy, "assignments"]):
            raise ValueError(f"Trade reconciliation failed: {strategy}")
    return values, summary[["ending", "total_return", "max_drawdown", "sharpe", "puts",
                            "assignments", "interest", "realized_return"]]


def accuracy(folder, weekly):
    f = pd.read_csv(folder / "forecasts.csv", parse_dates=["as_of", "last_label"])
    if not f.last_label.le(f.as_of).all():
        raise ValueError("Training target completed after signal")
    complete = f.dropna(subset=["actual_vol"])
    samples = {"rolling": complete, "nonoverlap": complete.iloc[::5]} if weekly else {"quarter": complete}
    reported = pd.read_csv(folder / "forecast_errors.csv")
    rows = []
    for sample, block in samples.items():
        for model in MODELS + (("trailing5", "trailing20") if weekly else ("trailing", "prior")):
            error = 100 * (block[f"{model}_vol"] - block.actual_vol)
            metrics = error.abs().mean(), np.sqrt((error ** 2).mean())
            idx = ((reported["sample"] == sample) & (reported.model == model) if weekly
                   else reported.forecast == f"{model}_vol")
            np.testing.assert_allclose(metrics, reported.loc[idx, ["mae_pp", "rmse_pp"]].iloc[0])
            rows.append((sample, model, len(error), *metrics))
            if not weekly:
                other = error[block.quarter != "2025Q2"]
                rows.append(("quarter_ex_2025Q2", model, len(other), other.abs().mean(),
                             np.sqrt((other ** 2).mean())))
    return rows


def main():
    q, w = DATA / "model_comparison", DATA / "weekly_comparison"
    quarterly, q_table = portfolios(q)
    weekly, w_table = portfolios(w)
    controls = ["walk_forward", "first_fit", "legacy_4pct", "buy_hold", "cash", "dip_dca", "rsi_sma"]
    pd.testing.assert_frame_equal(quarterly[controls], weekly[controls])
    if len(weekly) != 741:
        raise ValueError("Unexpected evaluation period")
    errors = pd.DataFrame(accuracy(q, False) + accuracy(w, True),
                          columns=["sample", "model", "windows", "mae_pp", "rmse_pp"])
    static = pd.read_csv(DATA / "risk_search/comparison.csv",
                         usecols=["period", "label", "total_return", "max_drawdown", "sharpe", "puts",
                                  "assignments", "realized_return"])
    schedule = pd.read_csv(DATA / "walk_forward/walk_forward_quarters.csv",
                           usecols=["quarter", "fit_end", "first_session", "last_session", "label",
                                    "quarterly_return", "puts", "assignments"])
    if not schedule.fit_end.lt(schedule.first_session).all():
        raise ValueError("Late threshold selection")
    np.testing.assert_allclose((1 + schedule.quarterly_return).prod(), 1 + w_table.at["walk_forward", "total_return"])
    OUT.mkdir(parents=True, exist_ok=True)
    static.to_csv(OUT / "exploratory.csv", index=False)
    schedule.to_csv(OUT / "calibration.csv", index=False)
    errors.to_csv(OUT / "forecast_errors.csv", index=False)
    q_table.to_csv(OUT / "quarterly.csv")
    w_table.to_csv(OUT / "weekly.csv")
    print(f"Verified {len(weekly)} sessions, {len(q_table) + len(w_table)} portfolio paths, "
          f"{len(controls)} identical controls, {len(errors)} forecast summaries.")


if __name__ == "__main__":
    main()

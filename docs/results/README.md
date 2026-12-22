# Replication tables

These are aggregate outputs, not market data. The [paper](../paper.md)
explains the assumptions and compares the results.

| File | Scope |
| --- | --- |
| [exploratory.csv](exploratory.csv) | Same-close search controls and selected rules. The full replay includes calibration dates. |
| [calibration.csv](calibration.csv) | Twelve quarterly choices, training cutoffs, trading dates and forward returns for the base wheel. |
| [quarterly.csv](quarterly.csv) | Next-session portfolios with quarterly forecasts and matched controls. |
| [weekly.csv](weekly.csv) | Same trading dates and controls, using five-session forecasts. |
| [forecast_errors.csv](forecast_errors.csv) | Mean absolute and root mean squared errors in annualized volatility percentage points. |

Returns and drawdowns are fractions (0.01 means 1%). Drawdown is a positive
loss magnitude. Ending balances and interest are dollars. Sharpe is annualized
above cash. Blank cells denote unavailable or inapplicable measures, not zero.
Put sales and assignments count events, not individual contracts. The primary
return marks open positions; realized return carries assigned shares at cost.

`_strike` changes strike distance only. `_strike_vrp` also uses the forecast
in the implied-minus-forecast volatility screen. In the forecast table,
`rolling` uses all complete five-session windows; `nonoverlap` takes every
fifth one. `quarter_ex_2025Q2` is a sensitivity check, not the main score.

[publish_results.py](../../publish_results.py) rebuilds these tables from
local output files. It checks marks, returns, drawdowns, Sharpe ratios,
execution timing, displayed bid size, forecast scores and consistency
across the seven shared controls. See the [run order](../../README.md#run-with-local-data).

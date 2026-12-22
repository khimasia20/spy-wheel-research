# SPY Wheel Research

[Read the final paper (PDF)](docs/spy-wheel-research.pdf) |
[Read on GitHub](docs/paper.md) |
[Downloadable results and definitions](docs/results/)

**Do better volatility forecasts improve the SPY wheel?** Not consistently
in this backtest. XGBoost had the lowest five-session forecast error, but
using that forecast to choose strikes and screen premiums produced a lower
Sharpe ratio than either trailing five-day volatility or a 4% minimum strike
discount. Buying and holding SPY earned the highest total return.

### Main results

Each portfolio started with $1 million. These are cumulative marked returns
over the same 741 sessions, January 2, 2024 to December 14, 2026. Sharpe
uses daily returns above cash, annualized. Drawdown is shown as a loss magnitude.

| Strategy | Return | Max drawdown | Sharpe |
| --- | ---: | ---: | ---: |
| SPY buy and hold | 52.39% | 18.76% | 0.694 |
| Wheel: frozen first selection | 17.47% | 1.11% | 1.156 |
| Wheel: 4% minimum OTM | 26.13% | 5.98% | 0.615 |
| Wheel: trailing five-day volatility, both screens | 30.29% | 11.34% | 0.590 |
| Wheel: quarterly XGBoost, both screens | 24.87% | 6.01% | 0.577 |
| Wheel: weekly XGBoost, both screens | 26.52% | 10.34% | 0.485 |
| Cash | 13.94% | 0.00% | Undefined |

The frozen rule's high Sharpe came from a period with **zero assignments
in 98 put sales**. Interest contributed $141,202 of its $174,694 gain.
This sample does not establish how the rule performs after assignment.
The earlier five-year search used same-close fills and included calibration
data. Its results are separate from this next-session comparison.

## Strategy

How does a cash-secured SPY wheel compare with buy-and-hold, buying dips,
and an RSI/SMA crossover rule? This Python project simulates the strategies
and records daily portfolio values and trades. It does not place orders.

The wheel starts with $1 million split equally between Monday and Friday
expirations. Each side sells puts, takes assignment at expiration, then sells
covered calls at the assigned strike until the shares are called away.
The next option can be sold on the following trading day. The model uses
closing bids, credits cash at the effective federal funds rate, and charges
that rate plus 50 basis points on negative cash balances.

## Rebuild the paper

The PDF and Markdown share a manuscript in [docs/build_paper.py](docs/build_paper.py).
The checked-in summary tables are sufficient to render both, without vendor
access. Run these commands from the repository root:

```powershell
python -m pip install reportlab
python docs/build_paper.py
```

## Simulation setup

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-data.txt
python spy_wheel.py --help
```

## Run the included sample

The [sample and source notes](sample/README.md) cover 1,003 trading sessions
from December 15, 2021 through December 12, 2025. Run from the sample
directory so the relative input and output paths stay separate from local
research data. No API key is needed for this example.

```powershell
Push-Location sample
python ../spy_wheel.py --rule distance --min-otm-pct 4
Pop-Location
```

## Run with local data

The following commands run from the repository root. The full five-year
vendor extracts, credentials, vendor software, trades and daily portfolio
paths stay local. Only the documented sample and aggregate findings are included.

To reproduce the study rather than the sample, first supply the local
extracts described under [Data preparation](#data-preparation). The public
sample alone cannot reproduce the full evaluation. Run in order:

```powershell
python -m pip install -r requirements-ml.txt reportlab
python prepare_spy_history.py
python wheel_search.py
python walk_forward.py
python compare_volatility.py
python weekly_volatility.py
python weekly_wheel.py
python -m unittest discover -s tests
python publish_results.py
python docs/build_paper.py
```

`publish_results.py` checks the saved simulations before replacing the
aggregate CSVs. The paper describes this specific data vintage; review
the narrative and fixed date ranges before using a different sample.

The standalone `spy_wheel.py` examples below use these separate inputs:

| File | Contents |
| --- | --- |
| `data/options/spy_mon_fri_eod.parquet` | Daily SPY chains including expiration, strike, right, bid, ask and bid size |
| `data/spy/spy_options_sessions.parquet` | Matching sessions, SPY prices, dividends, splits, adjusted open/close, SMA 75/200 and RSI 7 |
| `data/spy/effr.parquet` | New York Fed overnight rates: effectiveDate and percentRate |

```powershell
python spy_wheel.py --rule distance --min-otm-pct 4
python spy_wheel.py --rule distance --min-otm-pct 2
python spy_wheel.py --rule delta
python spy_wheel.py --rule hybrid
```

The distance rule targets premium near 0.18% of strike. The delta rule
targets estimated absolute delta of 0.15 to 0.20. The hybrid requires
both a 2% strike discount and a minimum 0.18% premium. Default runs include
the equity benchmarks. Use `--realized-only` for a wheel-only report that
holds assigned shares at cost and defers premium recognition to settlement.
Results go under `data/spy/`; use `--output` to choose a separate folder.

## Five-year risk search

Run `python wheel_search.py` after preparing the local five-year files.
This uses the sized chains (Dubach, then ThetaData), matching SPY sessions,
IvyDB equity history for volatility warm-up, and New York Fed rates.
It does not use or overwrite the public sample. Run the regression checks
with `python -m unittest discover -s tests`.

The search compares 252 combinations (including disabled filters) and
three legacy premium-target rules. The new rules choose the highest
closing bid divided by strike among fully sized OTM puts passing all
active screens. No eligible put means skipping that expiration. Calls
remain at the assignment strike. The search uses the nearest available
Monday or Friday expiration in the respective sleeve, not a fixed 7 DTE.

| Put filter | Thresholds in addition to off |
| --- | --- |
| Maximum estimated absolute delta | 0.10, 0.15, 0.20, 0.25, 0.30 |
| Minimum ATM IV minus trailing volatility (percentage points) | 0, 2, 3, 5, 8 |
| Minimum distance below SPY in expected moves | 0.50, 0.75, 1, 1.25, 1.50, 2 |

ATM implied volatility and strike-specific delta are European approximations
from the option midpoints, using near-ATM put-call parity to infer carry.
An expected move is spot times annualized ATM IV times sqrt(calendar DTE / 365).
The volatility spread is a proxy, not realized future variance: the forecast
is the trailing 20-session adjusted log-return standard deviation times sqrt(252).
Signals and assumed fills use the same closing snapshot. No early exercise,
option commissions or additional slippage are modeled.

Each window starts fresh at $1 million. Selection maximizes the lower of
the training (2022-2024) and validation (2025) annualized daily Sharpe ratios
above cash, subject to 60 and 20 put sales respectively. Ranking excludes
2026. The continuous five-year replay includes the selection period and is
not an independent test. The output in `data/wrds/risk_search/` includes:

- `search.csv`: training and validation results, scores and frozen selections.
- `all_thresholds.csv`: all settings including 2026 and full-period diagnostics.
  Blank thresholds are disabled; blank scores failed the activity or Sharpe check.
- `comparison.csv`, daily and event Parquet files: selected settings and controls.
  Return and drawdown fields are fractions. Risk uses marked equity. Realized
  values exclude open option premiums and carry assigned shares at cost.

## Quarterly walk-forward

Run `python walk_forward.py` with the local five-year inputs. The first two
calendar years are for calibration. At each quarter boundary the script
fits all 150 three-filter rules on the previous 24 months, stopping before
the first day of the new quarter. Each candidate starts at $1 million for
its training replay and must sell at least 20 puts per 12-month half.
The score is the smaller of the two annualized daily excess-return Sharpe
ratios, with ties broken by lower two-year drawdown, then label. If no
rule qualifies, keep the previous rule (cash before the first selection).

The forward account starts once, with $500,000 per weekday. New rules
affect only new puts. Cash, assigned shares, open contracts and skipped
cycles carry over. At the prior close, rank eligible puts by bid/strike
for the nearest matching expiration strictly after execution day. Use
only the selected contract at the next session's closing bid, conditional
on enough displayed size and the put still being OTM. A failed execution
skips that expiration. Calls use the assigned strike and retry if needed.
The available end-of-day data cannot establish actual fills, and the
indicators use historical snapshots rather than vintage data releases.

Outputs go to `data/wrds/walk_forward/`. See `walk_forward_quarters.csv`
for training cutoffs, thresholds and forward performance, `training_grid.csv`
for all fits, and `comparison.csv` for matched-period benchmarks. The
first-fit control freezes the initial selection. Both wheel controls use
the same next-session fills as walk-forward, unlike the earlier same-close
search. Daily and event Parquet files preserve marks and entry dates.
Quarter returns compound; the final quarter may be incomplete.

## Conv1D volatility experiment

With the local five-year data, completed walk-forward run and Dubach
`data/wrds/raw/supplement_underlying.parquet` available:

```powershell
python -m pip install -r requirements-ml.txt
python conv_wheel.py
```

The CPU model uses the last 126 daily log returns, their absolute values
and log rolling standard deviations over 5, 21 and 63 sessions. Two 1D
convolutions and pooling feed a linear prediction of log annualized
realized volatility (sample standard deviation of adjusted log returns
over the next three calendar months, times sqrt(252)). SPY returns start
in November 1999. Prices from separate sources are differenced separately.

Each quarter uses an expanding history cut off before its first session.
Monthly training anchors overlap, so the number of independent quarters
is much smaller than the number of examples. Only completed labels enter
the feature scaling, target scaling and training. Each fit averages three
fixed-seed models trained for 60 epochs. No forward returns tune the network.
The provisional preview uses a separate fit with historical features ending
at the same calendar day of the month as the latest observation. It excludes
the partial month from training targets and never enters the replay.

The comparison reuses the previously selected quarterly delta, volatility
spread and distance thresholds. The strike-only variant replaces ATM IV in
the expected move with the quarterly forecast: spot times forecast times
sqrt(calendar days from signal to expiry / 365). This assumes constant
volatility within a quarter. The dual variant also replaces trailing RV in
the ATM IV minus RV screen. Delta is still derived from the option chain.
The prior-quarter control uses the previous quarter's realized volatility
for strike distance only. All wheels use the same next-session bid rules.

See `data/wrds/conv1d/` for `comparison.csv`, `forecasts.csv`,
`forecast_errors.csv`, `next_quarter.csv`, `portfolio_values.parquet`
and per-wheel daily values, trades and quarterly returns. Sharpe uses
marked daily returns minus aligned overnight cash returns, annualized
by sqrt(252). It is undefined for strategies with zero excess volatility.
Forecast errors exclude the unfinished quarter; portfolio returns include
available sessions in it. These are historical simulations, not live fills.

## Four-model comparison

After the same setup as the Conv1D experiment, run
`python compare_volatility.py` from the project root. The run retrains all
four models, uses the saved walk-forward thresholds and checks the three
wheel controls against the original daily portfolio values. Outputs are
in `data/wrds/model_comparison/` so earlier runs are preserved.

Each quarter uses only preceding data. The target is annualized SPY
close-to-close realized volatility in the next calendar quarter.

- **Conv1D** uses the original three-seed neural model described above.
- **GARCH(1,1)** estimates variance dynamics from daily percent returns
  centered on the historical mean, with Gaussian quasi-maximum likelihood
  and persistence constrained below one. It projects 63 daily variances,
  averages, annualizes, and takes the square root. A mid-month preview
  first advances the variance through the remaining weekdays.
- **HAR-RV proxy** fits a linear regression of log volatility on the log
  annualized RMS returns for the last 1, 5 and 22 sessions. Squared daily
  returns stand in for intraday realized variance, so this is a daily-close
  adaptation, not a replication using high-frequency data.
- **XGBoost** fits 80 depth-two trees to log volatility using the HAR
  inputs plus return sums, standard deviations, downside second moments
  and largest absolute returns over 5, 22, 63 and 126 sessions.

The regression, tree and neural models share monthly training anchors and
completed three-month labels. GARCH uses all available daily returns.
No model is tuned on the comparison quarters. Model forecasts are held
constant throughout each quarter. The `_strike` variants change only
the minimum distance below spot. The `_strike_vrp` variants also subtract
the model forecast from ATM implied volatility for the premium screen.
All use the same weekly strike eligibility and next-session execution rules.
Forecast errors are in volatility percentage points, and returns and
drawdowns are fractions. For the error and strategy rankings, see
`forecast_errors.csv` and `comparison.csv`, respectively.

## Weekly volatility walk-forward

After the quarterly four-model run, use the same environment and input files:

```powershell
python weekly_volatility.py
python weekly_wheel.py
```

The weekly experiment holds the quarter-by-quarter risk thresholds fixed at
their previously selected values. It changes volatility forecasts, not the
execution, fees, funding, portfolio resets or rules for covered calls.
Forecasts target the annualized standard deviation of the next five adjusted
SPY log returns. The wheel still scales the annual forecast by the actual
calendar time from signal to expiry, so holiday expirations need not have
exactly five sessions. Only the preceding close is available for a signal.

At the close before each trading week, refit GARCH, HAR and XGBoost on
expanding history. After the initial 60 epochs, the three Conv1D members
keep their initial scalers and optimizer state and take one more full
training pass per week. Supervised training targets are five sessions
apart and fully observed before the first trade of the week. GARCH uses
the full daily return sequence. Within the week, the fitted models consume
updated trailing inputs at each close; GARCH updates its variance state.

In `data/wrds/weekly_comparison/`, `forecasts.csv` records training and
signal dates, predictions, and subsequent outcomes. Only prediction fields
and dates enter the wheel. `forecast_errors.csv` reports both rolling
windows and every fifth window to avoid overlapping outcomes. The last
incomplete windows are not scored but still produce trading signals.
`comparison.csv` contains the matched daily replay results, including
trailing-volatility controls. `weekly_vs_quarterly.csv` compares each
model's strike-only and strike-plus-premium configurations; changes are
weekly minus quarterly. Neither is an independent validation period for
the other. No live fills are implied.

## Data preparation

- `download_spy_options.py` retrieves SPY quotes from ThetaData. With an
  authenticated local Theta Terminal, use `--local-terminal`. The optional
  PowerShell launcher expects Java and the vendor JAR in `data/theta-terminal/`.
- `prepare_spy_history.py` builds separate five-year research samples from
  local WRDS OptionMetrics, [Dubach](https://github.com/anahatsingh-ui/options-dataset-hist),
  ThetaData, yfinance and New York Fed extracts. It expects the original
  export filenames in the script. These samples are **not** the default
  wheel inputs. WRDS quotes lack displayed bid sizes, which the current
  execution rule requires. Do not substitute sizes from a different feed.
- `download_sp500.py`, `rsi.py`, `sma.py` and `backtest.py` support the
  separate S&P 500 indicator experiments. Using present-day constituents
  for historical periods introduces survivorship bias.

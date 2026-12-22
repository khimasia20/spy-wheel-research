# Do better volatility forecasts improve the SPY wheel?

*SPY Wheel Research, khimasia20. Final study. United States equity options, 2021-2026.*

### Abstract

We test whether forecasts of how much SPY will move help an investor choose which puts to sell. The investor reserves cash for assignment and sells covered calls after acquiring shares. Four forecasting models compete against simple rules in a simulation with two expiration schedules and $1 million of starting capital.

From January 2, 2024 to December 14, 2026, XGBoost had the smallest average error for five-session volatility. Its weekly wheel earned 26.52%, but its Sharpe ratio of 0.485 trailed both the same model updated quarterly (0.577) and a simple 4% out-of-the-money rule (0.615). Forecast accuracy alone did not identify the best trading rule.

[Figure 1. Annualized Sharpe ratio by forecast horizon (PDF, page 1)](spy-wheel-research.pdf#page=1)

*Both the strike and the premium screen use the forecast. Three models gained Sharpe when updated weekly. XGBoost lost Sharpe despite earning a higher cumulative return. See Table 5 for exact values.*

### What the experiment establishes

Buying and holding SPY produced the highest cumulative return, 52.39%. Keeping the wheel's first set of thresholds unchanged produced the highest Sharpe ratio, 1.156, but that portfolio never took assignment. Its record reveals little about what would happen after a large loss on assigned shares.

We distinguish the initial five-year search from the later 741-session comparison. In the latter, we selected contracts using prior information but compared multiple designs on the same history. The rankings describe this sample, not a guaranteed advantage.

## 1. Data and portfolio mechanics

The wheel collects option premiums while accepting the obligation to buy SPY at a fixed price. Substantial losses remain possible below that price. Once assigned, the investor owns the shares and gives up gains above the covered call strike in exchange for another premium [1, 2].

**Table 1. Data used in the main simulation**

| Series | First observation | Last observation | Observations |
| --- | ---: | ---: | ---: |
| SPY options: Dubach | 15 Dec 2021 | 12 Dec 2025 | 1,086,742 quotes |
| SPY options: ThetaData | 15 Dec 2025 | 14 Dec 2026 | 334,390 quotes |
| Matched SPY sessions | 15 Dec 2021 | 14 Dec 2026 | 1,254 days |
| Forward portfolios | 02 Jan 2024 | 14 Dec 2026 | 741 days |

*Sources: Dubach, ThetaData, OptionMetrics via WRDS and Yahoo Finance [8-11]. The two options files contain 1,421,132 contract-day quotes. The forward period is a subset, not additional data.*

### Price and rate alignment

The size-aware sample uses quotes and displayed sizes from the same feed. OptionMetrics lacked bid sizes, so we used it for equity history and separate cross-checks, not the main option chain. Raw SPY closes determine assignment. Dividend-adjusted returns train the models; the wheel credits dividends on shares held at the ex-date.

The longer SPY history begins in November 1999. We calculate returns within each source before joining the series, avoiding a jump between different adjustment bases. The switch in options vendors in December 2025 remains a potential source of differences in prices and liquidity.

### Trading cycle

Two independent $500,000 accounts target Monday and Friday expirations. Each chooses the nearest matching expiration strictly after the execution day, from quotes with 1 to 14 calendar days remaining. A standard contract represents 100 shares. Each account sells as many puts as its cash can cover, including the equity transfer fee.

After an in-the-money put expires, the account buys the shares and offers calls at that same strike until the shares are called away. Calls require a full-size bid and can be retried daily. Re-entry is no earlier than the next trading session. Holdings and balances carry across quarter boundaries.

Cash earns the effective federal funds rate on an actual/360 basis [12]. Negative balances cost 50 basis points more. Equity transfers cost 5 basis points. The model reinvests proceeds, holds options to expiry and disallows short stock.

## 2. From a fixed premium to risk limits

The original rule selects the out-of-the-money put whose bid divided by strike is closest to 0.18%. We compared it with rules that cap absolute put delta, require a minimum implied-minus-forecast volatility spread, and place strikes a minimum number of expected moves below SPY.

### Three screens for a new short put

For a spot price S, annual volatility v and d calendar days to expiry, we estimate one expected move as S times v times the square root of d/365. A distance multiple m requires a strike no higher than S minus m expected moves. Delta and at-the-money implied volatility come from option midpoints, using a European approximation and near-money put-call parity.

The volatility risk premium (VRP) screen is a proxy: annual implied volatility minus forecast realized volatility, in percentage points. It is not a variance swap premium. Among eligible puts we select the highest bid relative to strike. A failed screen skips the cycle.

**Table 2. Exploratory same-close replay, December 2021 to December 2026**

| Put selection | Return | Drawdown | Sharpe | Assignments |
| --- | ---: | ---: | ---: | ---: |
| Premium target only | 42.14% | 21.55% | 0.286 | 28 |
| Target + 2% minimum | 47.57% | 20.19% | 0.359 | 21 |
| Target + 4% minimum | 48.60% | 7.33% | 0.621 | 11 |
| Selected three screens | 45.08% | 3.67% | 0.867 | 12 |

*This replay includes selection data and assumes same-close execution. Do not compare these returns directly with the shorter next-session results on pages 5 and 6.*

Across 255 settings, the selected triple was a 0.10 delta cap, a 3-point spread and 1.5 expected moves. Selection maximized the weaker Sharpe of 2022-2024 training and 2025 validation, subject to 60 and 20 put sales. In a separate 2026 test this rule returned 5.81% with a 0.52% drawdown.

### Walk-forward selection

Before each of 12 quarters, we tested 150 triples on the preceding 24 months. We required 20 put sales in each half and ranked by the lower annual Sharpe, breaking ties by drawdown and then rule label. The first choice was 0.15 delta, a 2-point spread and 2 expected moves. We kept this rule as a frozen benchmark.

For the forward tests the previous close fixes the strike. The next session must offer a large enough closing bid for that contract, and a put must remain below spot. There is no substitution using execution-day prices.

## 3. Which model estimated volatility best?

The target is the sample standard deviation of future adjusted daily log returns, annualized by the square root of 252. Quarterly forecasts cover the next calendar quarter. Weekly forecasts cover the next five sessions. We exclude unfinished targets and never train on a label that has not ended.

### Four ways to forecast the size of a move

GARCH(1,1) projects conditional variance from past shocks and persistent volatility [3]. It averages 63 projected daily variances for a quarter or five for a week. Our HAR-RV adaptation regresses log volatility on daily, weekly and monthly measures [4]. We use squared close returns because we lack intraday realized variance.

XGBoost fits 80 depth-two trees using volatility, cumulative returns, downside moves and extremes [5]. Conv1D averages three neural networks that scan 126 sessions of returns, absolute returns and trailing volatility with two convolutional layers [6].

Quarterly fits use expanding histories and completed labels. For weekly trading, GARCH, HAR and XGBoost refit each week. Conv1D trains for 60 epochs initially and adds one pass per week with its original scaler. Each model refreshes its inputs daily. Weekly and quarterly experiments thus differ in training as well as horizon.

**Table 3. Forecast errors in annualized volatility percentage points**

| Model | Qtr MAE | Qtr RMSE | 5d MAE | 5d RMSE | Spaced MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conv1D | 3.75 | 5.65 | 5.25 | 9.16 | 5.27 |
| GARCH | 4.25 | 5.59 | 6.03 | 9.44 | 6.07 |
| HAR-RV proxy | 3.73 | 5.17 | 5.26 | 9.08 | 5.18 |
| XGBoost | 3.83 | 4.73 | 4.84 | 8.33 | 4.85 |

*MAE is mean absolute error. RMSE is root mean squared error and penalizes large misses more. Lower is better. Samples: 11 completed quarters, 737 rolling five-session windows and 148 spaced, non-overlapping windows.*

### One quarter changes the ranking

In 2025 Q2, realized volatility reached 31.83%. XGBoost forecast 23.89%, compared with 15.72% for Conv1D. Removing that quarter as a sensitivity check lowers Conv1D's quarterly RMSE to 3.02 points, versus 4.28 for XGBoost. The full sample remains the primary result.

XGBoost led on both weekly error measures. Its MAE was 4.84 points against 6.57 for simply repeating the last five sessions' volatility. Their trading results reversed that ordering.

## 4. Returns, drawdowns and cash income

Each strategy starts with $1 million on January 2, 2024. We mark shares at the closing price and subtract the midpoint value of open short options. Maximum drawdown measures the largest decline from a previous portfolio peak, including starting capital.

Sharpe is the daily mean return above the aligned cash return divided by the sample standard deviation of those excess returns, multiplied by the square root of 252 [7]. It is undefined when excess returns have no variation. All returns below are cumulative through December 14, 2026.

**Table 4. Matched performance over 741 sessions, ordered by Sharpe**

| Strategy | Ending value | Return | Drawdown | Sharpe |
| --- | ---: | ---: | ---: | ---: |
| Frozen first rule | $1,174,694 | 17.47% | 1.11% | 1.156 |
| SPY buy and hold | $1,523,865 | 52.39% | 18.76% | 0.694 |
| 4% minimum OTM | $1,261,264 | 26.13% | 5.98% | 0.615 |
| Trailing five days | $1,302,934 | 30.29% | 11.34% | 0.590 |
| Dip purchases | $1,363,637 | 36.36% | 18.23% | 0.494 |
| Weekly XGBoost | $1,265,210 | 26.52% | 10.34% | 0.485 |
| Weekly HAR-RV | $1,265,389 | 26.54% | 9.77% | 0.475 |
| Weekly Conv1D | $1,256,435 | 25.64% | 9.79% | 0.439 |
| Weekly GARCH | $1,228,389 | 22.84% | 10.08% | 0.364 |
| Base walk-forward | $1,198,644 | 19.86% | 6.69% | 0.293 |
| Cash / RSI-SMA | $1,139,369 | 13.94% | 0.00% | n/a |

*The four weekly models and trailing five-day rule use forecasts for both strike distance and the VRP screen. OTM means out of the money. The 4% minimum applies at selection, not necessarily at the next close.*

### Exposure mattered more than the ranking suggests

The frozen wheel sold 98 puts without assignment. Interest contributed $141,202 of its $174,694 gain. A cash-only account earned $139,369. Crediting interest is economically important, but the full gain cannot be attributed to selling options. Its 1.156 Sharpe reflects very little observed downside, not proof of low crash risk.

Recalibrating the base wheel every quarter increased its return from 17.47% to 19.86% but raised drawdown from 1.11% to 6.69%. It finished with 700 shares. Holding them at cost would show a 23.82% realized return and conceal $39,599 in unrealized losses.

The dip rule buys up to 20 installments after adjusted closes fall at least 1%. The 75/200-day moving-average crossover with a simultaneous seven-day RSI below 30 never triggered a purchase. That account therefore matched cash.

## 5. Forecast quality and trade selection

All model variants use the same quarterly risk thresholds. In the strike-only test the forecast sets expected-move distance, while the premium screen uses trailing 20-session volatility. The dual test also uses the forecast in the premium screen. The two tests isolate how the forecast enters the decision.

**Table 5. Changing the volatility horizon with risk thresholds held fixed**

| Model and use | Qtr return | 5d return | Qtr SR | 5d SR | 5d drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost, strike | 21.47% | 22.61% | 0.315 | 0.356 | 9.47% |
| XGBoost, dual | 24.87% | 26.52% | 0.577 | 0.485 | 10.34% |
| HAR-RV proxy, strike | 21.73% | 23.86% | 0.310 | 0.382 | 9.83% |
| HAR-RV proxy, dual | 24.24% | 26.54% | 0.401 | 0.475 | 9.77% |
| Conv1D, strike | 22.45% | 23.08% | 0.334 | 0.354 | 9.89% |
| Conv1D, dual | 22.87% | 25.64% | 0.358 | 0.439 | 9.79% |
| GARCH, strike | 22.49% | 22.51% | 0.336 | 0.336 | 9.97% |
| GARCH, dual | 21.50% | 22.84% | 0.310 | 0.364 | 10.08% |

*SR denotes annualized Sharpe. Qtr and 5d refer to the forecast horizon, not the holding period of the portfolio. The last column is the maximum drawdown of the five-session model over the entire evaluation period.*

### More trades, more risk

With XGBoost in both screens, the weekly version sold 130 puts versus 65 in the quarterly version. Each experienced nine assignments. Cumulative return rose 1.66 percentage points, but maximum drawdown grew from 6.01% to 10.34%. The quarterly version earned the higher Sharpe.

The simpler trailing five-day forecast sold 144 puts and took 11 assignments. It earned 30.29%, more than any of the four weekly models, yet its 11.34% drawdown was almost twice that of the 4% minimum-distance rule. The model with the lowest forecast error need not select the most profitable contracts.

### Why the objectives differ

Forecast errors give every window a vote. Trading returns depend on which trades pass the filters, how many contracts the account can sell and what happens after assignment. Two weeks with similar volatility can end on opposite sides of the strike. A forecast of dispersion alone does not specify the direction of a move or the loss conditional on assignment.

For this sample, the fixed 4% rule offers the clearest comparison: its 26.13% return was close to weekly XGBoost's 26.52%, with a smaller drawdown and a higher Sharpe. Neither wheel matched the total return of SPY.

## 6. Limits, conclusion and references

### What this backtest cannot establish

A displayed closing bid is not a guaranteed fill. The model omits early exercise, option commissions, taxes and extra slippage. Early assignment near dividends can change share ownership [2]. Signals rely on historical end-of-day files, not a point-in-time archive of vendor revisions.

The 741 sessions cover less than three years. Rolling targets overlap, the final quarter is incomplete and the same returns informed several design choices. The exercise also scales a fixed-horizon forecast to contracts of varying duration. The rankings are descriptive; small differences do not establish statistical superiority.

### Conclusion

The weekly models forecast volatility more accurately than trailing five-day volatility, but none beat that simple rule on Sharpe when both used the forecast for strike and premium selection. The evidence supports separating forecasting skill from trading performance and reporting the cash benchmark, open losses and assignment history alongside returns.

### References and data sources

*Reference entries link to the source. Market data access: December 15, 2026. The project archive contains the research code and aggregate exhibits, not the full licensed inputs.*

1. [Options Industry Council. Cash-Secured Put. Strategy overview and downside risk.](https://www.optionseducation.org/strategies/all-strategies/cash-secured-put)

2. [Options Industry Council. Covered Call (Buy/Write). Assignment and dividend risk.](https://www.optionseducation.org/strategies/all-strategies/covered-call-buy-write)

3. [Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31, 307-327.](https://doi.org/10.1016/0304-4076(86)90063-1)

4. [Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. Journal of Financial Econometrics 7, 174-196.](https://doi.org/10.1093/jjfinec/nbp001)

5. [Chen, T., and C. Guestrin (2016). XGBoost: A Scalable Tree Boosting System. KDD.](https://doi.org/10.1145/2939672.2939785)

6. [PyTorch. Conv1d: one-dimensional convolution. API reference.](https://docs.pytorch.org/docs/main/generated/torch.nn.Conv1d.html)

7. [Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management 21, 49-58.](https://web.stanford.edu/~wfsharpe/art/sr/SR.htm)

8. [Dubach, P. D. (2025). Historical Options Dataset. SPY archive, preservation mirror.](https://github.com/anahatsingh-ui/options-dataset-hist)

9. [ThetaData. SPY option end-of-day history, bids, offers and quote sizes.](https://www.thetadata.net/)

10. [Wharton Research Data Services (WRDS). OptionMetrics IvyDB US. SPY, SECID 109820.](https://wrds-www.wharton.upenn.edu/pages/get-data/optionmetrics/ivy-db-us/)

11. [Yahoo Finance. SPY historical prices and distributions, retrieved via yfinance.](https://finance.yahoo.com/quote/SPY/history/)

12. [Federal Reserve Bank of New York. Effective Federal Funds Rate. See repository rate notice.](https://www.newyorkfed.org/markets/reference-rates/effr)

13. [Research archive. SPY wheel code, sample, notices and aggregate replication tables.](https://github.com/khimasia20/spy-wheel-research)

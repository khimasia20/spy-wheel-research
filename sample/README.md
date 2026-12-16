# SPY research sample and sources

This is a separate, runnable sample, not a copy of the full five-year
mixed-vendor dataset. It runs from 2021-12-15 to 2025-12-12, the last date
in the public SPY archive. All sources below were accessed on 2026-12-15.

## Files included

| File | Rows | Source |
| --- | ---: | --- |
| [Option quotes](data/options/spy_mon_fri_eod.parquet) | 1,086,742 | Philipp D. Dubach, SPY annual option files, 2021-2025 |
| [SPY sessions](data/spy/spy_options_sessions.parquet) | 1,003 | Dubach, SPY underlying prices, plus locally calculated indicators |
| [Overnight rates](data/spy/effr.parquet) | 1,583 | Federal Reserve Bank of New York, Effective Federal Funds Rate (EFFR), 2020-08-20 to 2026-12-14 |

**Options and underlying prices.** Philipp D. Dubach (2025), *Historical
Options Dataset: SPY, QQQ, IWM*, [preservation mirror](https://github.com/anahatsingh-ui/options-dataset-hist/tree/main/spy),
[MIT license and copyright](LICENSE-Dubach.txt). The source files are
`spy/options_YYYY.parquet` and `spy/underlying_prices.parquet`.
The project retains calls and puts with Monday or Friday expirations
1-14 calendar days away. The quote date must be a SPY equity session.
Two archive records for 2024-01-15 were excluded. Bids and asks are
per-share quotes, not executed trades. The project calculates adjusted
opens, Wilder RSI(7), SMA(75) and SMA(200) after a year of warm-up.
These equity prices are a public alternative, not the WRDS price series.

**Rates.** Federal Reserve Bank of New York, [EFFR](https://www.newyorkfed.org/markets/reference-rates/effr),
[Markets API extract](https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json?startDate=2020-08-20&endDate=2026-12-14).
The project selected effective dates and annual rates in percent, sorted
them and converted the JSON to Parquet. The rate history extends beyond
the option sample. See the [required notice](NOTICE-NYFed.txt) and
[terms of use](https://www.newyorkfed.org/privacy/termsofuse).
The Dubach license does not apply to this file.

## Sources used only in local research

- [OptionMetrics IvyDB US via Wharton Research Data Services](https://wrds-www.wharton.upenn.edu/pages/get-data/optionmetrics/ivy-db-us/):
  SPY SECID 109820, Option Prices (2020-08-31 to 2025-08-29),
  Security Prices and Dividend Distribution History (including warm-up
  from 2019-08-29). [WRDS terms](https://wrds-www.wharton.upenn.edu/users/tou/).
- [ThetaData](https://www.thetadata.net/): daily SPY option quotes,
  2025-12-15 to 2026-12-14, including displayed bid sizes.
- [Yahoo Finance](https://finance.yahoo.com/quote/SPY/history/) via
  [yfinance](https://github.com/ranaroussi/yfinance): SPY prices and
  distributions after 2025-08-29 and S&P 500 equity histories.
- [DataHub S&P 500 companies](https://github.com/datasets/s-and-p-500-companies):
  current constituents for the separate indicator experiment.

The rolling five-year sample uses Dubach options for 2025-09-02 through
2025-12-12 between the WRDS and ThetaData series. Do not mix bid sizes
and prices from different sources. No private vendor extracts are included.

To rebuild this public subset from the source files, place the five
annual SPY files in `data/wrds/raw/` at the repository root as
`supplement_spy_YYYY.parquet`, the underlying file as
`supplement_underlying.parquet`, the archive license as
`supplement_LICENSE.txt` and the linked rate extract as `effr.json`.
Run `python export_public_sample.py` from the repository root.

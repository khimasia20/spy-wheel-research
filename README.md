# SPY Wheel Research

How does a cash-secured SPY wheel compare with buy-and-hold, buying dips,
and an RSI/SMA crossover rule? This Python project simulates the strategies
and records daily portfolio values and trades. It does not place orders.

The wheel starts with $1 million split equally between Monday and Friday
expirations. Each side sells puts, takes assignment at expiration, then sells
covered calls at the assigned strike until the shares are called away.
The next option can be sold on the following trading day. The model uses
closing bids, credits cash at the effective federal funds rate, and charges
that rate plus 50 basis points on negative cash balances.

## Setup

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
vendor extracts, credentials, vendor software and results stay local.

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

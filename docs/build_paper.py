"""Build the PDF and GitHub manuscript from the checked-in summary CSVs."""

import csv
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
TITLE = "Do better volatility forecasts improve the SPY wheel?"
REPO = "https://github.com/khimasia20/spy-wheel-research"
INK, TEAL, RUST = "#152D3C", "#00695E", "#AD4827"
MUTED, LINE, PALE = "#465E69", "#CEDADD", "#EDF4F3"
L, R = 55, 557
SANS, BOLD, SERIF = "Helvetica", "Helvetica-Bold", "Times-Roman"


def read(name):
    with (HERE / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


weekly = {r["strategy"]: r for r in read("weekly")}
quarterly = {r["strategy"]: r for r in read("quarterly")}
errors = {(r["sample"], r["model"]): r for r in read("forecast_errors")}
models = {"conv": "Conv1D", "garch": "GARCH", "har": "HAR-RV proxy", "xgb": "XGBoost"}


def pct(value):
    return f"{float(value):.2%}"


def sr(row):
    return f"{float(row['sharpe']):.3f}" if row["sharpe"] else "n/a"


class Paper:
    def __init__(self):
        self.pdf = canvas.Canvas(str(HERE / "spy-wheel-research.pdf"), pagesize=(612, 792), invariant=1)
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor("SPY Wheel Research / khimasia20")
        self.pdf.setSubject("A walk-forward comparison of volatility models and cash-secured SPY wheels")
        self.md = []
        self.n = 0

    def text(self, x, y, value, font=SANS, size=10, color=INK, right=False):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        draw = self.pdf.drawRightString if right else self.pdf.drawString
        draw(x, y, value)

    def line(self, y, x=L, end=R, color=LINE, width=.6):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, y, end, y)

    def block(self, value, font=SERIF, size=11.8, leading=15.4, color=INK, after=9):
        style = ParagraphStyle("copy", fontName=font, fontSize=size, leading=leading,
                               textColor=HexColor(color), splitLongWords=False)
        paragraph = Paragraph(escape(value), style)
        height = paragraph.wrap(R-L, 700)[1]
        self.y -= height
        paragraph.drawOn(self.pdf, L, self.y)
        self.y -= after

    def finish_page(self):
        print("Page", self.n, "bottom", round(self.y))
        if self.y < 46:
            raise ValueError(f"Overflow on page {self.n}")
        self.line(44)
        self.text(L, 28, "SPY WHEEL RESEARCH     /     HISTORICAL SIMULATION", BOLD, 8, MUTED)
        self.text(R, 28, f"{self.n:02}   /   07", BOLD, 9, TEAL, True)
        self.pdf.showPage()

    def page(self, section, title):
        if self.n:
            self.finish_page()
        self.n += 1
        self.pdf.bookmarkPage(str(self.n))
        self.pdf.addOutlineEntry(title, str(self.n))
        self.text(L, 750, f"{self.n:02}    /    {section.upper()}", BOLD, 9, TEAL)
        self.text(R, 750, "DATA THROUGH 14 DEC 2026", BOLD, 8, MUTED, True)
        self.line(739, color=TEAL, width=1.1)
        self.y = 720
        self.block(title, "Times-Bold", 31 if self.n == 1 else 23, 34 if self.n == 1 else 27, after=14)
        self.md.append(("# " if self.n == 1 else "## ") + title)

    def p(self, value):
        self.block(value)
        self.md.append(value)

    def h(self, value):
        self.y -= 5
        self.block(value, BOLD, 12.5, 16, TEAL, 5)
        self.md.append("### " + value)

    def note(self, value):
        self.block(value, SANS, 9.3, 12.3, MUTED, 11)
        self.md.append("*" + value + "*")

    def table(self, title, headings, rows, widths):
        self.y -= 4
        self.block(title, BOLD, 10, 13.5, INK, 6)
        assert sum(widths) == R-L
        lines = [headings, ["---"] + ["---:"] * (len(headings) - 1), *rows]
        self.md.extend(["**" + title + "**", "\n".join("| " + " | ".join(r) + " |" for r in lines)])
        for i, row in enumerate([headings] + rows):
            self.y -= 19
            if i == 0 or i % 2 == 0:
                self.pdf.setFillColor(HexColor(INK if i == 0 else PALE))
                self.pdf.rect(L, self.y, R-L, 19, fill=1, stroke=0)
            x = L
            for j, (w, value) in enumerate(zip(widths, row, strict=True)):
                font, size = (BOLD, 9) if not i else (SANS, 9.6)
                if self.pdf.stringWidth(value, font, size) > w-10:
                    raise ValueError(f"Cell too wide: {value}")
                self.text(x+w-6 if j else x+6, self.y+6, value, font, size,
                          INK if i else "#FFFFFF", bool(j))
                x += w
        self.line(self.y)
        self.y -= 9

    def ref(self, number, value, url):
        top = self.y
        self.block(f"[{number}]   {value}", SANS, 10, 13.1, INK, 8)
        self.pdf.linkURL(url, (L, self.y+7, R, top), relative=0, thickness=0)
        self.md.append(f"{number}. [{value}]({url})")

    def figure(self):
        self.md.append("[Figure 1. Annualized Sharpe ratio by forecast horizon (PDF, page 1)](spy-wheel-research.pdf#page=1)")
        self.block("Figure 1. Annualized Sharpe ratio by forecast horizon", BOLD, 10.5, 14)
        y = self.y
        x = lambda v: 187 + 351 * v / .70
        for v in [0, .1, .2, .3, .4, .5, .6, .7]:
            self.pdf.setStrokeColor(HexColor(LINE))
            self.pdf.setLineWidth(.4)
            self.pdf.line(x(v), y, x(v), y-118)
            self.text(x(v)-6, y-130, f"{v:.1f}", SANS, 8.5, MUTED)
        for i, name in enumerate(["xgb", "har", "conv", "garch"]):
            level = y-13-24*i
            self.text(L, level-3, models[name], BOLD, 9.5)
            a, b = [x(float(data[name + "_strike_vrp"]["sharpe"])) for data in (quarterly, weekly)]
            self.line(level, a, b, MUTED, 1.6)
            self.pdf.setFillColor(HexColor(RUST))
            self.pdf.rect(a-3.5, level-3.5, 7, 7, stroke=0, fill=1)
            self.pdf.setFillColor(HexColor(TEAL))
            self.pdf.circle(b, level, 4, stroke=0, fill=1)
        ref = x(float(weekly["legacy_4pct"]["sharpe"]))
        self.pdf.setDash(3, 2)
        self.pdf.setStrokeColor(HexColor(INK))
        self.pdf.setLineWidth(.9)
        self.pdf.line(ref, y, ref, y-117)
        self.pdf.setDash()
        self.text(ref-5, y-112, "4% wheel: 0.615", BOLD, 8.5, INK, True)
        self.text(L, y-105, "Square: quarterly", BOLD, 9, RUST)
        self.text(L, y-118, "Circle: weekly", BOLD, 9, TEAL)
        self.y -= 144

    def save(self):
        self.finish_page()
        self.pdf.save()
        (HERE / "paper.md").write_text("\n\n".join(self.md) + "\n", encoding="utf-8")


def manuscript(p):
    p.page("Empirical finance", TITLE)
    p.note("SPY Wheel Research, khimasia20. Final study. United States equity options, 2021-2026.")
    p.h("Abstract")
    p.p("We test whether forecasts of how much SPY will move help an investor choose which puts to sell. The investor reserves cash for assignment and sells covered calls after acquiring shares. Four forecasting models compete against simple rules in a simulation with two expiration schedules and $1 million of starting capital.")
    p.p("From January 2, 2024 to December 14, 2026, XGBoost had the smallest average error for five-session volatility. Its weekly wheel earned 26.52%, but its Sharpe ratio of 0.485 trailed both the same model updated quarterly (0.577) and a simple 4% out-of-the-money rule (0.615). Forecast accuracy alone did not identify the best trading rule.")
    p.figure()
    p.note("Both the strike and the premium screen use the forecast. Three models gained Sharpe when updated weekly. XGBoost lost Sharpe despite earning a higher cumulative return. See Table 5 for exact values.")
    p.h("What the experiment establishes")
    p.p("Buying and holding SPY produced the highest cumulative return, 52.39%. Keeping the wheel's first set of thresholds unchanged produced the highest Sharpe ratio, 1.156, but that portfolio never took assignment. Its record reveals little about what would happen after a large loss on assigned shares.")
    p.p("We distinguish the initial five-year search from the later 741-session comparison. In the latter, we selected contracts using prior information but compared multiple designs on the same history. The rankings describe this sample, not a guaranteed advantage.")

    p.page("Design", "1. Data and portfolio mechanics")
    p.p("The wheel collects option premiums while accepting the obligation to buy SPY at a fixed price. Substantial losses remain possible below that price. Once assigned, the investor owns the shares and gives up gains above the covered call strike in exchange for another premium [1, 2].")
    p.table("Table 1. Data used in the main simulation", ["Series", "First observation", "Last observation", "Observations"],
            [["SPY options: Dubach", "15 Dec 2021", "12 Dec 2025", "1,086,742 quotes"],
             ["SPY options: ThetaData", "15 Dec 2025", "14 Dec 2026", "334,390 quotes"],
             ["Matched SPY sessions", "15 Dec 2021", "14 Dec 2026", "1,254 days"],
             ["Forward portfolios", "02 Jan 2024", "14 Dec 2026", "741 days"]], [164,109,109,120])
    p.note("Sources: Dubach, ThetaData, OptionMetrics via WRDS and Yahoo Finance [8-11]. The two options files contain 1,421,132 contract-day quotes. The forward period is a subset, not additional data.")
    p.h("Price and rate alignment")
    p.p("The size-aware sample uses quotes and displayed sizes from the same feed. OptionMetrics lacked bid sizes, so we used it for equity history and separate cross-checks, not the main option chain. Raw SPY closes determine assignment. Dividend-adjusted returns train the models; the wheel credits dividends on shares held at the ex-date.")
    p.p("The longer SPY history begins in November 1999. We calculate returns within each source before joining the series, avoiding a jump between different adjustment bases. The switch in options vendors in December 2025 remains a potential source of differences in prices and liquidity.")
    p.h("Trading cycle")
    p.p("Two independent $500,000 accounts target Monday and Friday expirations. Each chooses the nearest matching expiration strictly after the execution day, from quotes with 1 to 14 calendar days remaining. A standard contract represents 100 shares. Each account sells as many puts as its cash can cover, including the equity transfer fee.")
    p.p("After an in-the-money put expires, the account buys the shares and offers calls at that same strike until the shares are called away. Calls require a full-size bid and can be retried daily. Re-entry is no earlier than the next trading session. Holdings and balances carry across quarter boundaries.")
    p.p("Cash earns the effective federal funds rate on an actual/360 basis [12]. Negative balances cost 50 basis points more. Equity transfers cost 5 basis points. The model reinvests proceeds, holds options to expiry and disallows short stock.")

    p.page("Selection", "2. From a fixed premium to risk limits")
    p.p("The original rule selects the out-of-the-money put whose bid divided by strike is closest to 0.18%. We compared it with rules that cap absolute put delta, require a minimum implied-minus-forecast volatility spread, and place strikes a minimum number of expected moves below SPY.")
    p.h("Three screens for a new short put")
    p.p("For a spot price S, annual volatility v and d calendar days to expiry, we estimate one expected move as S times v times the square root of d/365. A distance multiple m requires a strike no higher than S minus m expected moves. Delta and at-the-money implied volatility come from option midpoints, using a European approximation and near-money put-call parity.")
    p.p("The volatility risk premium (VRP) screen is a proxy: annual implied volatility minus forecast realized volatility, in percentage points. It is not a variance swap premium. Among eligible puts we select the highest bid relative to strike. A failed screen skips the cycle.")
    p.table("Table 2. Exploratory same-close replay, December 2021 to December 2026",
            ["Put selection", "Return", "Drawdown", "Sharpe", "Assignments"],
            [[name, pct(r["total_return"]), pct(r["max_drawdown"]), sr(r), r["assignments"]]
             for key, name in [("premium_otm0%", "Premium target only"), ("premium_otm2%", "Target + 2% minimum"),
                               ("premium_otm4%", "Target + 4% minimum"), ("0.1_3_1.5", "Selected three screens")]
             for r in read("exploratory") if r["period"] == "five_year" and r["label"] == key],
            [170,73,88,70,101])
    p.note("This replay includes selection data and assumes same-close execution. Do not compare these returns directly with the shorter next-session results on pages 5 and 6.")
    p.p("Across 255 settings, the selected triple was a 0.10 delta cap, a 3-point spread and 1.5 expected moves. Selection maximized the weaker Sharpe of 2022-2024 training and 2025 validation, subject to 60 and 20 put sales. In a separate 2026 test this rule returned 5.81% with a 0.52% drawdown.")
    p.h("Walk-forward selection")
    p.p("Before each of 12 quarters, we tested 150 triples on the preceding 24 months. We required 20 put sales in each half and ranked by the lower annual Sharpe, breaking ties by drawdown and then rule label. The first choice was 0.15 delta, a 2-point spread and 2 expected moves. We kept this rule as a frozen benchmark.")
    p.p("For the forward tests the previous close fixes the strike. The next session must offer a large enough closing bid for that contract, and a put must remain below spot. There is no substitution using execution-day prices.")

    p.page("Forecasts", "3. Which model estimated volatility best?")
    p.p("The target is the sample standard deviation of future adjusted daily log returns, annualized by the square root of 252. Quarterly forecasts cover the next calendar quarter. Weekly forecasts cover the next five sessions. We exclude unfinished targets and never train on a label that has not ended.")
    p.h("Four ways to forecast the size of a move")
    p.p("GARCH(1,1) projects conditional variance from past shocks and persistent volatility [3]. It averages 63 projected daily variances for a quarter or five for a week. Our HAR-RV adaptation regresses log volatility on daily, weekly and monthly measures [4]. We use squared close returns because we lack intraday realized variance.")
    p.p("XGBoost fits 80 depth-two trees using volatility, cumulative returns, downside moves and extremes [5]. Conv1D averages three neural networks that scan 126 sessions of returns, absolute returns and trailing volatility with two convolutional layers [6].")
    p.p("Quarterly fits use expanding histories and completed labels. For weekly trading, GARCH, HAR and XGBoost refit each week. Conv1D trains for 60 epochs initially and adds one pass per week with its original scaler. Each model refreshes its inputs daily. Weekly and quarterly experiments thus differ in training as well as horizon.")
    rows = []
    for key, name in models.items():
        q, w, n = (errors[k, key] for k in ("quarter", "rolling", "nonoverlap"))
        vals = [q["mae_pp"], q["rmse_pp"], w["mae_pp"], w["rmse_pp"], n["mae_pp"]]
        rows.append([name] + [f"{float(v):.2f}" for v in vals])
    p.table("Table 3. Forecast errors in annualized volatility percentage points",
            ["Model", "Qtr MAE", "Qtr RMSE", "5d MAE", "5d RMSE", "Spaced MAE"], rows,
            [112,70,80,70,78,92])
    p.note("MAE is mean absolute error. RMSE is root mean squared error and penalizes large misses more. Lower is better. Samples: 11 completed quarters, 737 rolling five-session windows and 148 spaced, non-overlapping windows.")
    p.h("One quarter changes the ranking")
    p.p("In 2025 Q2, realized volatility reached 31.83%. XGBoost forecast 23.89%, compared with 15.72% for Conv1D. Removing that quarter as a sensitivity check lowers Conv1D's quarterly RMSE to 3.02 points, versus 4.28 for XGBoost. The full sample remains the primary result.")
    p.p("XGBoost led on both weekly error measures. Its MAE was 4.84 points against 6.57 for simply repeating the last five sessions' volatility. Their trading results reversed that ordering.")

    p.page("Portfolios", "4. Returns, drawdowns and cash income")
    p.p("Each strategy starts with $1 million on January 2, 2024. We mark shares at the closing price and subtract the midpoint value of open short options. Maximum drawdown measures the largest decline from a previous portfolio peak, including starting capital.")
    p.p("Sharpe is the daily mean return above the aligned cash return divided by the sample standard deviation of those excess returns, multiplied by the square root of 252 [7]. It is undefined when excess returns have no variation. All returns below are cumulative through December 14, 2026.")
    cases = [("first_fit", "Frozen first rule"), ("buy_hold", "SPY buy and hold"),
             ("legacy_4pct", "4% minimum OTM"), ("trailing5_strike_vrp", "Trailing five days"),
             ("dip_dca", "Dip purchases"), ("xgb_strike_vrp", "Weekly XGBoost"),
             ("har_strike_vrp", "Weekly HAR-RV"), ("conv_strike_vrp", "Weekly Conv1D"),
             ("garch_strike_vrp", "Weekly GARCH"), ("walk_forward", "Base walk-forward"),
             ("cash", "Cash / RSI-SMA")]
    p.table("Table 4. Matched performance over 741 sessions, ordered by Sharpe",
            ["Strategy", "Ending value", "Return", "Drawdown", "Sharpe"],
            [[name, f"${float(weekly[k]['ending']):,.0f}", pct(weekly[k]["total_return"]),
              pct(weekly[k]["max_drawdown"]), sr(weekly[k])] for k, name in cases], [156,103,82,90,71])
    p.note("The four weekly models and trailing five-day rule use forecasts for both strike distance and the VRP screen. OTM means out of the money. The 4% minimum applies at selection, not necessarily at the next close.")
    p.h("Exposure mattered more than the ranking suggests")
    p.p("The frozen wheel sold 98 puts without assignment. Interest contributed $141,202 of its $174,694 gain. A cash-only account earned $139,369. Crediting interest is economically important, but the full gain cannot be attributed to selling options. Its 1.156 Sharpe reflects very little observed downside, not proof of low crash risk.")
    p.p("Recalibrating the base wheel every quarter increased its return from 17.47% to 19.86% but raised drawdown from 1.11% to 6.69%. It finished with 700 shares. Holding them at cost would show a 23.82% realized return and conceal $39,599 in unrealized losses.")
    p.p("The dip rule buys up to 20 installments after adjusted closes fall at least 1%. The 75/200-day moving-average crossover with a simultaneous seven-day RSI below 30 never triggered a purchase. That account therefore matched cash.")

    p.page("Trade-offs", "5. Forecast quality and trade selection")
    p.p("All model variants use the same quarterly risk thresholds. In the strike-only test the forecast sets expected-move distance, while the premium screen uses trailing 20-session volatility. The dual test also uses the forecast in the premium screen. The two tests isolate how the forecast enters the decision.")
    rows = []
    for model in ["xgb", "har", "conv", "garch"]:
        for suff, label in [("_strike", "strike"), ("_strike_vrp", "dual")]:
            key = model + suff
            a, b = quarterly[key], weekly[key]
            rows.append([models[model] + ", " + label, pct(a["total_return"]), pct(b["total_return"]),
                         sr(a), sr(b), pct(b["max_drawdown"])])
    p.table("Table 5. Changing the volatility horizon with risk thresholds held fixed",
            ["Model and use", "Qtr return", "5d return", "Qtr SR", "5d SR", "5d drawdown"],
            rows, [145,76,76,56,56,93])
    p.note("SR denotes annualized Sharpe. Qtr and 5d refer to the forecast horizon, not the holding period of the portfolio. The last column is the maximum drawdown of the five-session model over the entire evaluation period.")
    p.h("More trades, more risk")
    p.p("With XGBoost in both screens, the weekly version sold 130 puts versus 65 in the quarterly version. Each experienced nine assignments. Cumulative return rose 1.66 percentage points, but maximum drawdown grew from 6.01% to 10.34%. The quarterly version earned the higher Sharpe.")
    p.p("The simpler trailing five-day forecast sold 144 puts and took 11 assignments. It earned 30.29%, more than any of the four weekly models, yet its 11.34% drawdown was almost twice that of the 4% minimum-distance rule. The model with the lowest forecast error need not select the most profitable contracts.")
    p.h("Why the objectives differ")
    p.p("Forecast errors give every window a vote. Trading returns depend on which trades pass the filters, how many contracts the account can sell and what happens after assignment. Two weeks with similar volatility can end on opposite sides of the strike. A forecast of dispersion alone does not specify the direction of a move or the loss conditional on assignment.")
    p.p("For this sample, the fixed 4% rule offers the clearest comparison: its 26.13% return was close to weekly XGBoost's 26.52%, with a smaller drawdown and a higher Sharpe. Neither wheel matched the total return of SPY.")

    p.page("Interpretation", "6. Limits, conclusion and references")
    p.h("What this backtest cannot establish")
    p.p("A displayed closing bid is not a guaranteed fill. The model omits early exercise, option commissions, taxes and extra slippage. Early assignment near dividends can change share ownership [2]. Signals rely on historical end-of-day files, not a point-in-time archive of vendor revisions.")
    p.p("The 741 sessions cover less than three years. Rolling targets overlap, the final quarter is incomplete and the same returns informed several design choices. The exercise also scales a fixed-horizon forecast to contracts of varying duration. The rankings are descriptive; small differences do not establish statistical superiority.")
    p.h("Conclusion")
    p.p("The weekly models forecast volatility more accurately than trailing five-day volatility, but none beat that simple rule on Sharpe when both used the forecast for strike and premium selection. The evidence supports separating forecasting skill from trading performance and reporting the cash benchmark, open losses and assignment history alongside returns.")
    p.h("References and data sources")
    p.note("Reference entries link to the source. Market data access: December 15, 2026. The project archive contains the research code and aggregate exhibits, not the full licensed inputs.")
    sources = [
        ("Options Industry Council. Cash-Secured Put. Strategy overview and downside risk.", "https://www.optionseducation.org/strategies/all-strategies/cash-secured-put"),
        ("Options Industry Council. Covered Call (Buy/Write). Assignment and dividend risk.", "https://www.optionseducation.org/strategies/all-strategies/covered-call-buy-write"),
        ("Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31, 307-327.", "https://doi.org/10.1016/0304-4076(86)90063-1"),
        ("Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. Journal of Financial Econometrics 7, 174-196.", "https://doi.org/10.1093/jjfinec/nbp001"),
        ("Chen, T., and C. Guestrin (2016). XGBoost: A Scalable Tree Boosting System. KDD.", "https://doi.org/10.1145/2939672.2939785"),
        ("PyTorch. Conv1d: one-dimensional convolution. API reference.", "https://docs.pytorch.org/docs/main/generated/torch.nn.Conv1d.html"),
        ("Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management 21, 49-58.", "https://web.stanford.edu/~wfsharpe/art/sr/SR.htm"),
        ("Dubach, P. D. (2025). Historical Options Dataset. SPY archive, preservation mirror.", "https://github.com/anahatsingh-ui/options-dataset-hist"),
        ("ThetaData. SPY option end-of-day history, bids, offers and quote sizes.", "https://www.thetadata.net/"),
        ("Wharton Research Data Services (WRDS). OptionMetrics IvyDB US. SPY, SECID 109820.", "https://wrds-www.wharton.upenn.edu/pages/get-data/optionmetrics/ivy-db-us/"),
        ("Yahoo Finance. SPY historical prices and distributions, retrieved via yfinance.", "https://finance.yahoo.com/quote/SPY/history/"),
        ("Federal Reserve Bank of New York. Effective Federal Funds Rate. See repository rate notice.", "https://www.newyorkfed.org/markets/reference-rates/effr"),
        ("Research archive. SPY wheel code, sample, notices and aggregate replication tables.", REPO),
    ]
    for i, (value, link) in enumerate(sources, 1):
        p.ref(i, value, link)
    p.save()


if __name__ == "__main__":
    manuscript(Paper())

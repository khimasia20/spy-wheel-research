import unittest
from unittest.mock import patch

import pandas as pd

from walk_forward import (
    Book, CAPITAL, DelayedBook, FEE, Rule, calibrate, fit, prepare_replay,
    quarter_windows, quarterly_report, score_window, simulate,
)


class WalkForwardTests(unittest.TestCase):
    def test_windows_exclude_trading_quarter_and_include_partial_final_quarter(self):
        prices = pd.DataFrame(index=pd.bdate_range("2021-12-15", "2024-04-04"))
        windows = list(quarter_windows(prices))
        self.assertEqual([str(q) for q, _, _ in windows], ["2024Q1", "2024Q2"])
        for quarter, history, live in windows:
            self.assertLess(history.index.max(), quarter.start_time)
            self.assertGreaterEqual(history.index.min(), quarter.start_time - pd.DateOffset(years=2))
            with self.assertRaises(ValueError):
                fit(quarter, prices.loc[:live[0]], {}, {})
        self.assertEqual(windows[-1][2][-1], prices.index[-1])

    def test_future_observations_cannot_change_earlier_schedule(self):
        p = pd.DataFrame({"Close": 100.}, index=pd.bdate_range("2021-12-15", "2024-06-28"))

        def fake_fit(quarter, history, books, marks):
            label = "0.1_3_1.5" if history.Close.max() < 105 else "0.2_3_1.5"
            return pd.DataFrame([{"score": 1., "label": label}])

        with patch("walk_forward.fit", side_effect=fake_fit):
            base, _, _ = calibrate(p, {}, {})
            p.loc["2024-03-15", "Close"] = 110
            changed, _, _ = calibrate(p, {}, {})
        for day in base:
            self.assertEqual(base[day] == changed[day], day.quarter == 1)

    def test_prior_signal_and_no_execution_day_replacement(self):
        dates = pd.to_datetime(["2024-01-04", "2024-01-05"])
        expiry = pd.Timestamp("2024-01-12")
        inputs = {d: (100., .04, .16) for d in dates}
        rows = []
        for d in dates:
            for k in [95., 96., 100.]:
                put = {95.: .10, 96.: .20, 100.: 1.1}[k]
                if d == dates[1] and k == 95:
                    put = .30
                rows.extend([(d, expiry, "PUT", k, put, put + .02, 200),
                             (d, expiry, "CALL", k, put + 100 - k, put + 100 - k + .02, 200)])
        chain = pd.DataFrame(rows, columns=["quote_date", "expiration", "right", "strike",
                                           "bid", "ask", "bid_size"])
        books, _ = prepare_replay(pd.DataFrame(index=dates), inputs, chain)
        book = books[dates[-1], 4]
        args = Rule(), None, 50_000, 0, FEE
        order, _, _ = book.order(*args)
        self.assertEqual(order["strike"], 96.)
        self.assertEqual(order["signal_date"], dates[0])
        book.bids["PUT", 96.] = (.11, 200)
        self.assertEqual(book.order(*args)[0]["bid"], .11)
        book.bids["PUT", 96.] = (.11, 1)
        self.assertEqual(book.order(*args)[::2], (None, expiry))
        book.bids["PUT", 96.] = (.11, 200)
        book.spot = 95.9
        self.assertIsNone(book.order(*args)[0])

    def test_open_put_and_assigned_shares_cross_quarter_boundaries(self):
        dates = pd.to_datetime(["2024-06-28", "2024-07-01", "2024-07-05",
                                "2024-09-30", "2024-10-01", "2024-10-04"])
        prices = pd.DataFrame({"Close": [100., 99., 94., 94., 94., 99.], "Dividends": 0.}, index=dates)
        rates = pd.Series(0., index=dates)
        put = Book(dates[2], 8, 100., .25, .15, [(96., .30, 100, .15, 1.2)], {})
        call = Book(dates[5], 4, 94., .2, .18, [], {})
        books = {(dates[0], 4): DelayedBook(dates[0] - pd.Timedelta(days=1), dates[0], put,
                                             100., {("PUT", 96.): (.25, 100)}),
                 (dates[4], 4): DelayedBook(dates[3], dates[4], call, 94., {("CALL", 96.): (.12, 100)})}
        marks = {(d, dates[2]): {("PUT", 96.): .26} for d in dates[:2]}
        marks[dates[4], dates[5]] = {("CALL", 96.): .13}
        policy = lambda d: Rule(.2, 2, 1) if d.quarter == 2 else Rule(.1, 5, 2)
        _, daily, events = simulate(policy, prices, books, marks, rates, rates)
        trades = events[events.event != "skipped"]
        self.assertEqual(trades.event.tolist(), ["sold", "assigned", "sold", "called_away"])
        self.assertEqual(trades.strike.tolist(), [96.] * 4)
        self.assertEqual(trades.entry_rule.iloc[1], policy(dates[0]).label)
        report = quarterly_report(daily, events)
        self.assertGreater(report.ending_liability.iloc[0], 0)
        self.assertGreater(report.ending_shares.iloc[1], 0)
        self.assertEqual(report.starting.iloc[1], report.ending.iloc[0])
        self.assertAlmostEqual((1 + report.quarterly_return).prod(), daily.portfolio_value.iloc[-1] / CAPITAL)

    def test_activity_floor_and_weaker_year(self):
        dates = pd.bdate_range("2022-01-03", periods=42)
        daily = pd.DataFrame({"daily_return": [0., .01] * 20 + [-.01, .01],
                              "drawdown": 0., "cumulative_return": 0.}, index=dates)
        events = pd.DataFrame({"date": dates, "event": "sold", "shares_after": 0})
        rates = pd.Series(0., index=dates)
        score = score_window(daily, events, rates, dates[20])
        self.assertEqual(score["score"], score["sharpe_2"])
        self.assertTrue(pd.isna(score_window(daily, events.iloc[1:], rates, dates[20])["score"]))


if __name__ == "__main__":
    unittest.main()

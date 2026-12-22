import math
import unittest

import pandas as pd

from spy_wheel import run_wheel
from wheel_search import Book, CDF, FEE, Rule, implied, make_book, volatility


class TestWheelSearch(unittest.TestCase):
    def test_black_inversion(self):
        vol = 0.20 * math.sqrt(7 / 365)
        mid = 100 * (CDF(vol / 2) - CDF(-vol / 2))
        recovered, delta = implied(mid, 100, 100, 1, 100)
        self.assertAlmostEqual(recovered, vol, places=8)
        self.assertAlmostEqual(delta, CDF(-vol / 2), places=8)

    def test_combination_and_call(self):
        expiry = pd.Timestamp("2025-06-13")
        book = Book(expiry, 7, 100, .20, .16,
                    [(99, .90, 100, .2, .5), (96, .25, 100, .10, 1.5),
                     (95, .10, 100, .08, 1.8)], {96: (.02, 5)})
        rule = Rule(.10, 3, 1.5)
        put, _, _ = book.order(rule, None, 50_000, 0, FEE)
        self.assertEqual((put["strike"], put["contracts"]), (96, 5))
        skip, _, until = book.order(Rule(.1, 5, 1.5), None, 50_000, 0, FEE)
        self.assertIsNone(skip)
        self.assertEqual(until, expiry)
        call, _, _ = book.order(Rule(.1, 5, 1.5), 96, 500, 500, FEE)
        self.assertEqual((call["right"], call["strike"]), ("CALL", 96))
        self.assertIsNone(book.order(rule, 96, 500, 600, FEE)[0])

    def test_no_future_prices_in_rv(self):
        days = pd.bdate_range("2024-01-01", periods=32)
        prices = pd.DataFrame({"Adj Close": range(100, 132)}, index=days)
        expected = volatility(prices.iloc[25:], prices)
        prices.iloc[-1, 0] *= 2
        changed = volatility(prices.iloc[25:], prices)
        pd.testing.assert_series_equal(expected.iloc[:-1], changed.iloc[:-1])
        self.assertNotEqual(expected.iloc[-1], changed.iloc[-1])

    def test_legacy_replay_and_assignment(self):
        days = pd.bdate_range("2024-01-05", periods=7)
        prices = pd.DataFrame({"Close": [100.] * 5 + [94., 95.], "Dividends": 0.}, index=days)
        rates = pd.Series(0., index=days)
        expiry, next_expiry = days[5], days[5] + pd.Timedelta(days=7)
        rows = [("PUT", 96., .18, .2, 100), ("PUT", 95., .10, .12, 100),
                ("CALL", 96., .30, .32, 100)]
        chains, books = {}, {}
        for day, price in prices.Close.items():
            ex = expiry if day < expiry else next_expiry
            books[day] = make_book(day, ex, price, 0., .15, rows)
            frame = pd.DataFrame(rows, columns=["right", "strike", "bid", "ask", "bid_size"])
            chains[day] = frame.assign(expiration=ex).set_index(["expiration", "right", "strike"]).sort_index()
        args = prices, chains, 4, 500_000, .0018, FEE, rates, rates
        legacy, _ = run_wheel(*args)
        new, events = run_wheel(*args, select_trade=lambda day, weekday, *a:
                                books[day].order(Rule(original_otm=.04), *a))
        pd.testing.assert_frame_equal(legacy, new)
        self.assertEqual(events.event.tolist(), ["sold", "assigned", "sold"])
        self.assertEqual(events.date.tolist(), [days[0], days[5], days[6]])
        self.assertEqual(events.strike.tolist(), [96., 96., 96.])


if __name__ == "__main__":
    unittest.main()

import importlib.util
import unittest

import numpy as np
import pandas as pd

from wheel_search import Book, Rule


class StrikeTests(unittest.TestCase):
    def test_forecast_changes_strike_and_spread_independently(self):
        book = Book(pd.Timestamp("2024-05-17"), 7, 100., .12, .08,
                    [(98., .4, 100, .1, 1.20), (95., .16, 100, .05, 3.01)], {})
        args = None, 50_000, 0, .0005
        self.assertEqual(book.order(Rule(.15, 2, 1), *args)[0]["strike"], 98.)
        put = book.order(Rule(.15, 2, 1, strike_vol=.30), *args)[0]
        self.assertEqual(put["strike"], 95.)
        self.assertAlmostEqual(put["vrp_pp"], 4.)
        self.assertAlmostEqual(put["distance_em"], .05 / (.30 * np.sqrt(7 / 365)))
        self.assertIsNone(book.order(Rule(.15, 2, 1, strike_vol=.30, spread_vol=.30), *args)[0])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-ml.txt")
class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.bdate_range("2017-01-01", "2024-04-15")
        cls.returns = pd.Series(np.random.default_rng(18).normal(0, .01, len(dates)), index=dates)

    def test_no_future_observations_in_inputs_or_targets(self):
        from conv_volatility import training_data

        q = pd.Period("2024Q1")
        original = training_data(self.returns, q)
        changed = self.returns.copy()
        changed.loc["2024":] *= 100
        other = training_data(changed, q)
        for a, b in zip(original[:3], other[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(original[-1], pd.Timestamp("2023-12-29"))
        expected = self.returns.loc["2023-10":"2023-12"].std() * np.sqrt(252)
        self.assertAlmostEqual(np.exp(original[1][-1]), expected, places=6)

    def test_partial_month_is_never_a_training_target(self):
        from conv_volatility import training_data

        history = self.returns.loc[:"2023-12-14"]
        x, y, test, end = training_data(history, pd.Period("2024Q1"), provisional=True)
        self.assertEqual(end, pd.Timestamp("2023-11-30"))
        self.assertAlmostEqual(x[-1, 0, -1], history.at["2023-08-14"])
        self.assertAlmostEqual(test[0, 0, -1], history.iloc[-1])
        self.assertAlmostEqual(np.exp(y[-1]), history.loc["2023-09":"2023-11"].std() * np.sqrt(252))

    def test_unfinished_quarter_not_scored(self):
        from conv_volatility import evaluate

        forecasts = pd.DataFrame(dict(quarter=["2024Q1", "2024Q2"], conv_vol=.15,
                                      prior_vol=.14, trailing_vol=.13))
        scored, metrics = evaluate(self.returns, forecasts)
        self.assertTrue(pd.isna(scored.actual_vol.iloc[-1]))
        self.assertTrue(metrics.quarters.eq(1).all())


if __name__ == "__main__":
    unittest.main()

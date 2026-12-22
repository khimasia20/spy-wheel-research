import importlib.util
import unittest

import numpy as np
import pandas as pd


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("scipy", "torch", "xgboost")),
                     "Install requirements-ml.txt")
class ModelComparisonTests(unittest.TestCase):
    def test_variance_recursion_orders_shocks_correctly(self):
        from compare_volatility import variance_path

        squared = np.array([1., 3., 5., 0.])
        expected = [squared.mean()]
        for shock in squared:
            expected.append(.04 + .12 * shock + .8 * expected[-1])
        np.testing.assert_allclose(variance_path(squared, .04, .12, .8), expected)

    def test_har_horizons_end_at_last_observation(self):
        from compare_volatility import har_features

        window = np.arange(1., 31.) / 100
        actual = har_features(window[None, None, :])
        expected = [252 * np.mean(window[-n:] ** 2) for n in (1, 5, 22)]
        np.testing.assert_allclose(np.exp(2 * actual[0]), expected)

    def test_future_shock_does_not_change_any_forecast(self):
        from compare_volatility import challengers

        quarter = pd.Period("2024Q1")
        dates = pd.bdate_range("2013-01-01", "2024-06-30")
        values = pd.Series(np.random.default_rng(22).normal(0, .01, len(dates)), index=dates)
        original = challengers(values, quarter)
        values.loc["2024":] *= 15
        changed = challengers(values, quarter)
        self.assertEqual(original, changed)
        self.assertLess(original["alpha"] + original["beta"], 1.)
        for model in ("har", "garch", "xgb"):
            self.assertTrue(0 < original[model + "_vol"] < 1)

    def test_strike_and_premium_policies_are_separate(self):
        from compare_volatility import MODELS
        from conv_wheel import policies

        dates = pd.bdate_range("2024-01-02", "2024-03-28")
        end = pd.Timestamp("2023-12-29")
        schedule = pd.DataFrame([dict(quarter="2024Q1", fit_end=end, first_session=dates[0],
                                      last_session=dates[-1], label="0.15_2_2")])
        vols = {name + "_vol": .1 + i / 100 for i, name in enumerate(MODELS)}
        predictions = pd.DataFrame([dict(quarter="2024Q1", as_of=end, last_label=end,
                                         prior_vol=.17, **vols)])
        variants = policies(schedule, predictions, dates, MODELS)
        for model in MODELS:
            strike = variants[model + "_strike"][dates[0]]
            both = variants[model + "_strike_vrp"][dates[-1]]
            self.assertEqual(strike.strike_vol, vols[model + "_vol"])
            self.assertIsNone(strike.spread_vol)
            self.assertEqual(both.spread_vol, strike.strike_vol)
            self.assertEqual(both.label, schedule.label.iloc[0])
        predictions["garch_vol"] = np.nan
        with self.assertRaises(ValueError):
            policies(schedule, predictions, dates, MODELS)

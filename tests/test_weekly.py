import importlib.util
import unittest

import numpy as np
import pandas as pd


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("scipy", "torch", "xgboost")),
                     "Install requirements-ml.txt")
class WeeklyTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2021-01-01", periods=450)
        self.returns = pd.Series(np.random.default_rng(7).normal(0, .01, len(self.dates)), index=self.dates)

    def test_fit_excludes_incomplete_labels(self):
        from weekly_volatility import feature_matrix, LOOKBACK, training_set

        def build(series):
            windows = np.lib.stride_tricks.sliding_window_view(feature_matrix(series), LOOKBACK, axis=0)
            return training_set(series, windows, 419)

        x, target, last = build(self.returns)
        revised = self.returns.copy()
        revised.iloc[420:] *= 100
        changed, labels, _ = build(revised)
        np.testing.assert_array_equal(x, changed)
        np.testing.assert_array_equal(target, labels)
        stop = self.dates.get_loc(last)
        self.assertLessEqual(stop, 419)
        self.assertGreater(stop, 414)
        self.assertAlmostEqual(x[-1, 0, -1], self.returns.iloc[stop - 5])
        self.assertAlmostEqual(np.exp(target[-1]), self.returns.iloc[stop-4:stop+1].std() * np.sqrt(252))

    def test_garch_refresh_is_forward_only(self):
        from weekly_volatility import weekly_garch

        first = weekly_garch(self.returns.iloc[:420], [.01, -.04, .01])
        second = weekly_garch(self.returns.iloc[:420], [.01, -.04, .50])
        np.testing.assert_allclose(first[:3], second[:3])
        self.assertTrue(np.isfinite(first).all())

    def test_target_excludes_signal_and_partial_weeks(self):
        from weekly_volatility import score
        from weekly_wheel import FORECASTS

        signals = self.dates[-16:]
        predictions = pd.DataFrame({"as_of": signals, **{m + "_vol": .15 for m in FORECASTS}})
        scored, metrics = score(self.returns, predictions)
        self.assertAlmostEqual(scored.actual_vol.iloc[0], self.returns.iloc[-15:-10].std() * np.sqrt(252))
        self.assertEqual(scored.target_end.iloc[0], signals[5])
        self.assertTrue(scored.actual_vol.tail(5).isna().all())
        self.assertEqual(set(metrics.windows), {11, 3})

    def test_previous_session_signal_and_no_late_fit(self):
        from weekly_wheel import FORECASTS, policies

        dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"]).as_unit("ms")
        schedule = pd.DataFrame([dict(quarter="2024Q1", fit_end=dates[0], first_session=dates[1],
                                      last_session=dates[2], label="0.15_2_2")])
        frame = pd.DataFrame(dict(trade_date=dates[1:].as_unit("us"), as_of=dates[:-1].as_unit("us"),
                                  fit_end=dates[0], last_label=dates[0],
                                  **{m + "_vol": [.12, .14] for m in FORECASTS}))
        variants = policies(schedule, frame, dates)
        self.assertEqual(variants["xgb_strike"][dates[1]].strike_vol, .12)
        self.assertIsNone(variants["xgb_strike"][dates[1]].spread_vol)
        self.assertEqual(variants["xgb_strike_vrp"][dates[2]].spread_vol, .14)
        frame["last_label"] = dates[1]
        with self.assertRaises(ValueError):
            policies(schedule, frame, dates)

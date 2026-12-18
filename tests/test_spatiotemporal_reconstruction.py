import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from atlas.spatiotemporal_reconstruction import (
    ALPHAS, BUDGETS, FRAMES, History, blend, candidates,
    epoch_time, prior_coordinates, scan_day, select_configuration,
)


def mean_predict(x, y, q):
    return np.full(len(q), np.mean(y))


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2024, 5, 11, 2)
        self.x = np.array([[1., 0., 0.], [0., 1., 0.]])
        self.q = np.array([[0., 0., 1.]])
        self.history = History(self.now - timedelta(hours=2), self.x, np.array([8., 12.]))

    def test_coordinate_alignment(self):
        np.testing.assert_allclose(
            prior_coordinates(self.x[:1], "geographic", 2),
            [[np.sqrt(3)/2, -0.5, 0.]], atol=1e-12)
        np.testing.assert_array_equal(prior_coordinates(self.x, "solar", 2), self.x)

    def test_innovation_reconciles_constant_offset(self):
        result = candidates(self.x, np.array([13., 17.]), self.q,
                            self.history, self.now, mean_predict)
        for frame in FRAMES:
            np.testing.assert_allclose(result[f"Persistence_{frame}"], [10.])
            np.testing.assert_allclose(result[f"Innovation_{frame}"], [15.])

    def test_rejects_future_and_stale_history(self):
        for lag in (-2, 0, 4):
            history = History(self.now - timedelta(hours=lag), self.x, self.history.y)
            with self.assertRaises(ValueError):
                candidates(self.x, np.ones(2), self.q, history, self.now, mean_predict)

    def test_blend_zero_recovers_spatial(self):
        np.testing.assert_array_equal(blend(np.array([3.]), np.array([30.]), 0), [3.])

    def test_selection_keeps_static_option_and_budget_separate(self):
        rows = []
        for budget in BUDGETS:
            for frame in FRAMES:
                for alpha in ALPHAS:
                    target = 0. if budget == 500 else 0.75
                    rows.append(dict(context=budget, frame=frame, alpha=alpha,
                                     rmse=1 + abs(alpha - target)))
        config, _ = select_configuration(pd.DataFrame(rows))
        self.assertEqual(config[500]["alpha"], 0.)
        self.assertEqual(config[3500]["alpha"], 0.75)

    def test_scan_uses_previous_context_not_previous_truth(self):
        x, q = self.x, self.q
        class Multi:
            @staticmethod
            def cases(day):
                for hour, value in [(0, 10), (2, 15), (6, 20), (8, 25)]:
                    yield (f"observations_{day}T{hour:02d}-00-00", "Europe", 500,
                           x, np.full(2, value), q, np.array([999.]))
        rows = list(scan_day(Multi, "2024-05-11", None, mean_predict))
        self.assertEqual([epoch_time(key["epoch"]).hour for key, _, _ in rows], [2, 8])
        np.testing.assert_array_equal(rows[0][2]["Persistence_solar"], [10.])
        np.testing.assert_array_equal(rows[1][2]["Persistence_solar"], [20.])


if __name__ == "__main__":
    unittest.main()

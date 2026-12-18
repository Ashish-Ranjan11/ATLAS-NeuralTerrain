import unittest
from datetime import datetime, timedelta
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import adaptive_temporal_fusion as m
from atlas import spatiotemporal_reconstruction as t


def fold(base=2., solar=1., geo=3.):
    result = {("spatial", 0.0): base}
    for frame, score in [("solar", solar), ("geographic", geo)]:
        for a in t.ALPHAS[1:]:
            result[(frame, a)] = score
    return result


class GateTests(unittest.TestCase):
    def test_spatial_fallback_if_insufficient_blocks(self):
        self.assertEqual(m.choose_gate([fold(), fold()], 16).alpha, 0)

    def test_consistent_gain_selects_solar_and_smallest_tied_weight(self):
        gate = m.choose_gate([fold()] * 4, 64)
        self.assertEqual((gate.frame, gate.alpha), ("solar", 0.25))

    def test_weak_gain_rejected(self):
        self.assertEqual(m.choose_gate([fold(solar=1.95)] * 4, 64).alpha, 0)

    def test_one_large_win_not_enough(self):
        self.assertEqual(m.choose_gate([fold(base=10, solar=1),
                                      fold(base=1, solar=1.1),
                                      fold(base=1, solar=1.1),
                                      fold(base=1, solar=1.1)], 64).alpha, 0)

    def test_fallback_identical_to_static(self):
        pred = np.array([1., 2.])
        np.testing.assert_array_equal(m.adaptive_prediction({"TrendResidual": pred},
                                      m.choose_gate([], 0)), pred)

    def test_blocks_remove_geographically_corresponding_history(self):
        rng = np.random.default_rng(42)
        clusters = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        x = np.repeat(clusters, 20, axis=0) + rng.normal(0, .001, (80, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        now = datetime(2024, 5, 11, 2)
        old_x = t.prior_coordinates(x, "geographic", 2)
        history = t.History(now - timedelta(hours=2), old_x, np.ones(len(x)))
        blocks = list(m.validation_blocks(x, history, now))
        self.assertEqual(len(blocks), 4)
        used = set()
        for context, target, previous in blocks:
            self.assertFalse(set(context) & set(target))
            self.assertFalse(used & set(target))
            used.update(target)
            np.testing.assert_array_equal(context, previous)

    def test_future_history_rejected(self):
        now = datetime(2024, 5, 11, 2)
        x = np.array([[1., 0., 0.]])
        with self.assertRaises(ValueError):
            list(m.validation_blocks(x, t.History(now + timedelta(hours=2), x, np.ones(1)), now))

    def test_reproduction_guard(self):
        old = pd.DataFrame([dict(date="2024-05-11", epoch="e", region="r", context=500,
                                 model="TrendResidual", queries=5, rmse=1.)])
        self.assertEqual(m.check_reproduction(old, old, ["2024-05-11"]), 1)
        with self.assertRaises(RuntimeError):
            m.check_reproduction(old.assign(rmse=2.), old, ["2024-05-11"])

    def test_synthetic_scan_and_export(self):
        rng = np.random.default_rng(42)
        clusters = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        x = np.repeat(clusters, 20, axis=0) + rng.normal(0, .001, (80, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = np.array([[0., -1., 0.], [0., 0., -1.]])
        class Multi:
            @staticmethod
            def cases(day):
                for hour in (0, 2, 4):
                    yield (f"observations_{day}T{hour:02d}-00-00", "region", 500,
                           x, 8 + x[:, 0] + hour, q, 8 + q[:, 0] + hour)
        def predict(x, y, q):
            A = np.column_stack([np.ones(len(x)), x])
            beta = np.linalg.solve(A.T @ A + .01*np.eye(4), A.T @ y)
            return np.column_stack([np.ones(len(q)), q]) @ beta
        cases = list(m.scan_cases(Multi, "2024-05-11", "development", None, predict,
                                  {500: {"frame": "geographic", "alpha": .75}}))
        results = pd.DataFrame([r for rows, _ in cases for r in rows])
        decisions = pd.DataFrame([d for _, d in cases])
        self.assertEqual(len(results), 14)
        self.assertEqual(len(decisions), 2)
        self.assertTrue(np.isfinite(results.rmse).all())
        with tempfile.TemporaryDirectory() as folder:
            m.export(results, decisions, Path(folder))
            self.assertTrue((Path(folder) / "gate_summary.csv").is_file())
            self.assertEqual(len(pd.read_csv(Path(folder) / "paired_comparisons.csv")), 2)


if __name__ == "__main__":
    unittest.main()

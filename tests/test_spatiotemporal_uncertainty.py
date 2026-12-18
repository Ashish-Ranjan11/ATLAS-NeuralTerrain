import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from atlas import spatiotemporal_uncertainty as m
from atlas import spatiotemporal_reconstruction as t


def fixture(day=t.CALIBRATION_DATE):
    n = 40
    distance = np.tile([50., 200., 600., 900.], 10)
    y = np.linspace(10, 20, n)
    return pd.DataFrame({
        "date": day, "epoch": ["e" + str(i // 8) for i in range(n)],
        "condition": "test", "region": "r", "context": 500,
        "distance_km": distance, "difficulty": np.full(n, 2.),
        "temporal_scale": np.full(n, 3.), "truth": y,
        **{model: y + np.linspace(-2, 2, n) for model in m.MODELS},
    })


class IntervalTests(unittest.TestCase):
    def test_distance_bands(self):
        np.testing.assert_array_equal(m.distance_band([0., 99.9, 100., 499.9, 500.]),
                                      ["0-100", "0-100", "100-500", "100-500", "500+"])

    def test_quantile(self):
        self.assertEqual(m.empirical_quantile(np.arange(1, 11), .9), 10)

    def test_calibration_only_may_10(self):
        with self.assertRaises(ValueError):
            m.fit_calibration(fixture("2024-05-11"))

    def test_small_band_fallback(self):
        cfg = m.fit_calibration(fixture())
        self.assertTrue(cfg[cfg.band != "all"].fallback_global.all())

    def test_widths_do_not_depend_on_truth(self):
        cal = m.fit_calibration(fixture())
        test = fixture("2024-05-11")
        original, mask = m.interval_widths(test, cal, m.MODELS[0], "TemporalDisagreement", .95)
        changed, mask2 = m.interval_widths(test.assign(truth=10000.), cal, m.MODELS[0],
                                            "TemporalDisagreement", .95)
        np.testing.assert_array_equal(original, changed)
        np.testing.assert_array_equal(mask, mask2)

    def test_support_mask(self):
        cal = m.fit_calibration(fixture())
        test = fixture("2024-05-11")
        test.loc[0, "distance_km"] = 1000.
        for method in m.METHODS:
            _, supported = m.interval_widths(test, cal, m.MODELS[0], method, .95)
            self.assertEqual(supported.sum(), 39)

    def test_monotonic_levels(self):
        cal = m.fit_calibration(fixture())
        for method in m.METHODS:
            x, _ = m.interval_widths(fixture(), cal, m.MODELS[0], method, .9)
            y, _ = m.interval_widths(fixture(), cal, m.MODELS[0], method, .95)
            self.assertTrue((y >= x).all())

    def test_summary_counts_and_export(self):
        cal = m.fit_calibration(fixture())
        points = fixture("2024-05-11")
        points.loc[0, "distance_km"] = 901.
        rows = m.case_intervals(points, cal)
        self.assertEqual(len(rows), 5 * 3 * 4 * 2)
        summary = m.summarize(rows, ["context", "model", "method", "level"])
        self.assertTrue((summary.supported == 39).all())
        self.assertTrue((summary.unsupported_points == 1).all())
        self.assertTrue((summary.interval_score >= summary.mean_width).all())
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(m.export(points, cal, Path(folder)), len(rows))
            self.assertTrue((Path(folder) / "condition_summary.csv").exists())

    def test_synthetic_scan_matches_adaptive_and_no_query_leakage(self):
        from atlas import adaptive_temporal_fusion as adaptive
        rng = np.random.default_rng(42)
        clusters = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        x = np.repeat(clusters, 20, axis=0) + rng.normal(0, .001, (80, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = np.array([[0., -1., 0.], [0., 0., -1.]])
        class Multi:
            offset = 0.
            @classmethod
            def cases(cls, day):
                for h in (0, 2, 4):
                    yield (f"observations_{day}T{h:02d}-00-00", "region", 500,
                           x, 8 + x[:, 0] + h, q, 8 + q[:, 0] + h + cls.offset)
        def predict(x, y, q):
            A = np.column_stack([np.ones(len(x)), x])
            beta = np.linalg.solve(A.T @ A + .01*np.eye(4), A.T @ y)
            return np.column_stack([np.ones(len(q)), q]) @ beta
        frozen = {500: {"frame": "geographic", "alpha": .75}}
        ref = pd.DataFrame([r for rows, _ in adaptive.scan_cases(
            Multi, "2024-05-11", "development", None, predict, frozen) for r in rows])
        cases = list(m.scan(Multi, "2024-05-11", "development", None, predict, frozen))
        result = pd.DataFrame([r for _, rows in cases for r in rows])
        self.assertEqual(m.assert_reproduction(result, ref, ["2024-05-11"]), 14)
        a = pd.concat([points for points, _ in cases])
        Multi.offset = 10000.
        b = pd.concat([points for points, _ in m.scan(
            Multi, "2024-05-11", "development", None, predict, frozen)])
        pd.testing.assert_frame_equal(a.drop(columns="truth"), b.drop(columns="truth"))

    def test_reproduction_guard(self):
        ref = pd.DataFrame([dict(date="2024-05-11", epoch="e", region="r", context=500,
                                 model="ContextAdaptiveTemporal", queries=5, rmse=2.)])
        self.assertEqual(m.assert_reproduction(ref, ref, ["2024-05-11"]), 1)
        with self.assertRaises(RuntimeError):
            m.assert_reproduction(ref.assign(rmse=1.), ref, ["2024-05-11"])


if __name__ == "__main__":
    unittest.main()

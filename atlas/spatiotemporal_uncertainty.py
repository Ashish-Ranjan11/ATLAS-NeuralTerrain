"""Empirical prediction intervals for causal GNSS field reconstruction.

Calibration uses May 10 only. All predictive scales depend on available
context/history and query geometry, never the withheld query labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from atlas import spatiotemporal_reconstruction as temporal
from atlas import adaptive_temporal_fusion as adaptive

MODELS = ("TrendResidual", "CausalTemporalFusion", "ContextAdaptiveTemporal")
METHODS = ("FixedWidth", "DistanceConditioned", "ContextAdaptive", "TemporalDisagreement")
LEVELS = (0.90, 0.95)
BANDS = ("0-100", "100-500", "500+")
MIN_BAND_POINTS = 100
MIN_BAND_CASES = 5
MIN_SCALE = 0.5
CASE_KEYS = ["date", "epoch", "region", "context", "condition"]


def nearest_km(x, q):
    chord, _ = cKDTree(x).query(q)
    return 2 * adaptive.EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))


def distance_band(distance):
    distance = np.asarray(distance)
    return np.where(distance < 100, BANDS[0], np.where(distance < 500, BANDS[1], BANDS[2]))


def difficulty_scale(gate, y):
    """Spatial block CV difficulty, with robust observation-only fallback."""
    value = gate.baseline_rmse
    if not np.isfinite(value):
        value = 1.4826 * np.median(np.abs(y - np.median(y)))
    return max(MIN_SCALE, float(value))


def scales(x, y, q, gate, models):
    n = len(q)
    difficulty = difficulty_scale(gate, y)
    # Difference between causal solar innovation and current spatial reconstruction.
    # Both are generated from context, never query observations.
    disagreement = np.abs(models["Innovation_solar"] - models["TrendResidual"])
    return {
        "distance_km": nearest_km(x, q),
        "difficulty": np.full(n, difficulty),
        "temporal_scale": np.hypot(difficulty, disagreement),
        "disagreement": disagreement,
    }


def empirical_quantile(values, level):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration scores must be finite and nonempty")
    # Conservative finite-sample order statistic; no exchangeability assumed.
    rank = min(len(values), int(np.ceil((len(values) + 1) * level)))
    return float(values[rank - 1])


def read_gate_configuration(path):
    conf = json.loads(path.read_text())
    expected = {
        "strategy": "context_only_geographic_block_cross_validation",
        "min_blocks": adaptive.MIN_BLOCKS, "max_blocks": adaptive.MAX_BLOCKS,
        "block_radius_km": adaptive.BLOCK_RADIUS_KM,
        "min_hidden": adaptive.MIN_HIDDEN, "max_hidden": adaptive.MAX_HIDDEN,
        "min_relative_gain": adaptive.MIN_RELATIVE_GAIN,
        "seed": adaptive.SEED, "min_win_fraction": "2/3 rounded up",
    }
    for name, value in expected.items():
        if conf.get(name) != value:
            raise ValueError(f"Adaptive gate configuration mismatch: {name}")
    return conf


def scan(multi, day, condition, data, predict, frozen):
    multi.DATA = data
    history = {}
    found = 0
    for epoch, region, budget, x, y, q, truth in multi.cases(day):
        now = temporal.epoch_time(epoch)
        key = (region, budget)
        previous = history.get(key)
        if previous is not None and now <= previous.epoch:
            raise RuntimeError("Non-increasing history timestamps")
        history[key] = temporal.History(now, x.copy(), y.copy())
        if not temporal.valid_history(previous, now):
            continue
        gate = adaptive.select_gate(x, y, previous, now, predict)
        models = temporal.candidates(x, y, q, previous, now, predict)
        config = frozen[budget]
        models["CausalTemporalFusion"] = temporal.blend(
            models["TrendResidual"], models[f"Innovation_{config['frame']}"], config["alpha"])
        models["ContextAdaptiveTemporal"] = adaptive.adaptive_prediction(models, gate)
        features = scales(x, y, q, gate, models)
        if not all(np.isfinite(v).all() for v in features.values()):
            raise RuntimeError("Non-finite uncertainty features")
        metadata = {"date": day, "condition": condition, "epoch": epoch, "region": region,
                    "context": budget}
        points = pd.DataFrame({
            **metadata, **features, "truth": truth,
            "gate_frame": gate.frame, "gate_alpha": gate.alpha,
            **{name: models[name] for name in MODELS},
        })
        rows = [{**metadata, "model": name, "queries": len(truth),
                 **temporal.metrics(truth, pred)} for name, pred in models.items()]
        found += 1
        print(f"{day} {epoch} {region} {budget}: {gate.frame} alpha={gate.alpha:.2f}", flush=True)
        yield points, rows
    if not found:
        raise RuntimeError(f"No matched cases for {day}")


def score_scale(frame, method):
    if method in ("FixedWidth", "DistanceConditioned"):
        return np.ones(len(frame))
    if method == "ContextAdaptive":
        return frame.difficulty.to_numpy(float)
    if method == "TemporalDisagreement":
        return frame.temporal_scale.to_numpy(float)
    raise ValueError(f"Unknown interval method: {method}")


def fit_calibration(points):
    if set(points.date) != {temporal.CALIBRATION_DATE}:
        raise ValueError("Calibration must contain only May 10")
    rows = []
    for budget, case in points.groupby("context"):
        max_dist = float(case.distance_km.max())
        case = case.assign(band=distance_band(case.distance_km))
        for model in MODELS:
            for method in METHODS:
                # Fixed uses all points; other methods can use distance bins.
                for band in ("all",) if method == "FixedWidth" else BANDS:
                    sub = case if band == "all" else case[case.band == band]
                    n_cases = len(sub[CASE_KEYS].drop_duplicates())
                    fallback = (band != "all" and
                                (len(sub) < MIN_BAND_POINTS or n_cases < MIN_BAND_CASES))
                    if fallback:
                        sub = case
                    errors = np.abs(sub.truth.to_numpy() - sub[model].to_numpy())
                    normalized = errors / score_scale(sub, method)
                    for level in LEVELS:
                        rows.append({
                            "context": int(budget), "model": model, "method": method,
                            "band": band, "level": level,
                            "quantile": empirical_quantile(normalized, level),
                            "max_distance_km": max_dist,
                            "calibration_points": len(sub),
                            "calibration_cases": len(sub[CASE_KEYS].drop_duplicates()),
                            "fallback_global": fallback,
                        })
    if not rows:
        raise RuntimeError("No calibration data")
    return pd.DataFrame(rows)


def interval_widths(points, calibration, model, method, level):
    """Return half-widths using only features and frozen calibration."""
    budgets = points.context.unique()
    if len(budgets) != 1:
        raise ValueError("Expected a single context budget")
    cfg = calibration[(calibration.context == budgets[0]) & (calibration.model == model)
                      & (calibration.method == method) & (calibration.level == level)]
    if cfg.empty or cfg.max_distance_km.nunique() != 1:
        raise ValueError("Missing or inconsistent calibration")
    lookup = cfg.set_index("band")["quantile"]
    bands = np.full(len(points), "all") if method == "FixedWidth" else distance_band(points.distance_km)
    quantiles = lookup.reindex(bands).to_numpy(float)
    half_width = quantiles * score_scale(points, method)
    support = points.distance_km.to_numpy() <= float(cfg.max_distance_km.iloc[0])
    if not np.isfinite(half_width).all() or np.any(half_width < 0):
        raise RuntimeError("Invalid interval widths")
    return half_width, support


def case_intervals(points, calibration):
    rows = []
    for key, case in points.groupby(CASE_KEYS, sort=True):
        metadata = dict(zip(CASE_KEYS, key))
        for model in MODELS:
            errors = np.abs(case.truth.to_numpy() - case[model].to_numpy())
            for method in METHODS:
                for level in LEVELS:
                    half_width, support = interval_widths(case, calibration, model, method, level)
                    e, h = errors[support], half_width[support]
                    covered = e <= h
                    width = 2 * h
                    score = width + 2 / (1 - level) * np.maximum(e - h, 0)
                    rows.append({**metadata, "model": model, "method": method, "level": level,
                                 "points": len(errors), "supported": len(e),
                                 "covered": int(covered.sum()),
                                 "width_sum": float(width.sum()), "score_sum": float(score.sum()),
                                 "case_coverage": float(covered.mean()) if len(e) else np.nan})
    return pd.DataFrame(rows)


def summarize(rows, keys):
    grouped = rows.groupby(keys, as_index=False).agg(
        points=("points", "sum"), supported=("supported", "sum"),
        covered=("covered", "sum"), width_sum=("width_sum", "sum"),
        score_sum=("score_sum", "sum"), cases=("points", "size"),
        supported_cases=("case_coverage", "count"),
        case_balanced_coverage=("case_coverage", "mean"))
    supported = grouped.supported.replace(0, np.nan)
    grouped["unsupported_points"] = grouped.points - grouped.supported
    grouped["support_pct"] = 100 * grouped.supported / grouped.points
    grouped["coverage_pct"] = 100 * grouped.covered / supported
    grouped["case_balanced_coverage_pct"] = 100 * grouped.pop("case_balanced_coverage")
    grouped["mean_width"] = grouped.width_sum / supported
    grouped["interval_score"] = grouped.score_sum / supported
    grouped["coverage_gap_pp"] = grouped.coverage_pct - 100 * grouped.level
    return grouped.drop(columns=["width_sum", "score_sum"])


def assert_reproduction(rows, reference, dates):
    keys = ["date", "epoch", "region", "context", "model"]
    cols = keys + ["queries", "rmse"]
    old = reference[reference.date.isin(dates)][cols]
    match = rows[cols].merge(old, on=keys, how="outer", suffixes=("_new", "_old"),
                             indicator=True, validate="one_to_one")
    if (not (match["_merge"] == "both").all()
            or not np.array_equal(match.queries_new, match.queries_old)
            or not np.allclose(match.rmse_new, match.rmse_old, rtol=1e-6, atol=1e-5)):
        raise RuntimeError("Adaptive benchmark reproduction failed")
    return len(match)


def export(points, calibration, out):
    metrics = case_intervals(points, calibration)
    metrics.to_csv(out / "case_interval_metrics.csv", index=False)
    keys = ["context", "model", "method", "level"]
    for name, group in {"overall": keys, "condition": ["condition"] + keys,
                        "daily": ["date"] + keys, "regional": ["region"] + keys}.items():
        summarize(metrics, group).to_csv(out / f"{name}_summary.csv", index=False)
    overall = pd.read_csv(out / "overall_summary.csv")
    print("\n95% INTERVALS — ALL EVALUATION DATES")
    print(overall[overall.level == .95][["context", "model", "method", "coverage_pct",
          "mean_width", "interval_score", "support_pct"]].to_string(index=False))
    return len(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-data", type=Path, default=Path("out/gnss/real_los"))
    parser.add_argument("--validation-data", type=Path, default=Path("out/gnss/independent_observations"))
    parser.add_argument("--temporal-reference", type=Path, default=Path("out/gnss/spatiotemporal_reconstruction"))
    parser.add_argument("--adaptive-reference", type=Path, default=Path("out/gnss/adaptive_temporal_fusion"))
    parser.add_argument("--out", type=Path, default=Path("out/gnss/spatiotemporal_uncertainty"))
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    from atlas import multiscale_reconstruction as multi

    if args.out.resolve() in (args.temporal_reference.resolve(), args.adaptive_reference.resolve()):
        raise ValueError("Refusing to overwrite prior experiments")
    frozen = adaptive.read_frozen(args.temporal_reference / "configuration.json", multi)
    gate_config = read_gate_configuration(args.adaptive_reference / "configuration.json")
    if gate_config["frozen_comparator"] != {str(k): v for k, v in frozen.items()}:
        raise ValueError("Frozen temporal comparator does not match adaptive experiment")
    reference = pd.read_csv(args.adaptive_reference / "results.csv")
    dates = {"2024-05-11": temporal.DATES["2024-05-11"]} if args.development_only else temporal.DATES
    if not set(dates).issubset(set(reference.date)):
        raise ValueError("Run the full adaptive benchmark first")
    paths = {temporal.CALIBRATION_DATE: args.development_data, **{
        day: args.development_data if day == "2024-05-11" else args.validation_data for day in dates}}
    missing = [str(root / f"observations_{day}T{h:02d}-00-00.csv")
               for day, root in paths.items() for h in range(0, 24, 2)
               if not (root / f"observations_{day}T{h:02d}-00-00.csv").is_file()]
    if missing:
        raise FileNotFoundError("Missing snapshots:\n" + "\n".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)

    def predict(x, y, q):
        return multi.predict(x, y, q, [temporal.CONFIG])["TrendResidual_L1200_N0.1"]

    print("INTERVAL CALIBRATION:", temporal.CALIBRATION_DATE, flush=True)
    calibration_points = pd.concat([points for points, _ in scan(
        multi, temporal.CALIBRATION_DATE, "calibration", paths[temporal.CALIBRATION_DATE],
        predict, frozen)], ignore_index=True)
    calibration = fit_calibration(calibration_points)
    calibration.to_csv(args.out / "interval_calibration.csv", index=False)
    points_list, rows, completed = [], [], []
    for day, condition in dates.items():
        print("\nEVALUATION:", day, condition, flush=True)
        for points, comparison in scan(multi, day, condition, paths[day], predict, frozen):
            points_list.append(points)
            rows.extend(comparison)
        completed.append(day)
        matched = assert_reproduction(pd.DataFrame(rows), reference, completed)
        print("REPRODUCED COMPARATORS:", matched, flush=True)
        records = pd.concat(points_list, ignore_index=True)
        intervals = export(records, calibration, args.out)
    (args.out / "configuration.json").write_text(json.dumps({
        "calibration_date": temporal.CALIBRATION_DATE, "evaluation_dates": dates,
        "models": MODELS, "methods": METHODS, "levels": LEVELS, "bands": BANDS,
        "min_band_points": MIN_BAND_POINTS, "min_band_cases": MIN_BAND_CASES,
        "minimum_scale": MIN_SCALE, "distance_support": "max calibration distance per budget",
        "matched_comparator_rows": matched, "interval_case_rows": intervals,
        "calibration_points": len(calibration_points),
        "evaluation_query_records": len(records),
    }, indent=2) + "\n")
    print("\nBENCHMARK COMPLETE:", intervals, "interval-case evaluations")
    print("SAVED:", args.out)


if __name__ == "__main__":
    main()

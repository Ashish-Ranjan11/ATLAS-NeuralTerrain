"""Causal two-hour GNSS reconstruction benchmark.

Previous context and current context share a fixed geographical exclusion
region. The previous epoch never supplies hidden query observations.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

BUDGETS = (500, 3500)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FRAMES = ("solar", "geographic")
LAG = timedelta(hours=2)
CONFIG = (1200, 0.1)
CALIBRATION_DATE = "2024-05-10"
DATES = {
    "2024-05-11": "development",
    "2024-03-17": "reference",
    "2024-03-24": "storm_period",
    "2024-10-10": "storm_period",
    "2024-10-13": "reference",
}

Predictor = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class History:
    epoch: datetime
    x: np.ndarray
    y: np.ndarray


def epoch_time(epoch: str) -> datetime:
    return datetime.strptime(epoch, "observations_%Y-%m-%dT%H-%M-%S")


def rotate_longitude(x: np.ndarray, degrees: float) -> np.ndarray:
    theta = np.radians(degrees)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.asarray(x) @ rotation.T


def prior_coordinates(x: np.ndarray, frame: str, lag_hours: float) -> np.ndarray:
    """Map current solar-relative positions into the prior coordinate frame."""
    if frame == "solar":
        return x
    if frame == "geographic":
        return rotate_longitude(x, -15 * lag_hours)
    raise ValueError(f"Unknown frame: {frame}")


def valid_history(history: History | None, now: datetime) -> bool:
    return history is not None and now - history.epoch == LAG


def candidates(
    x: np.ndarray, y: np.ndarray, q: np.ndarray,
    history: History, now: datetime, predict: Predictor,
) -> dict[str, np.ndarray]:
    """No query truth is accepted by the prediction interface."""
    if not valid_history(history, now):
        raise ValueError("History must precede the target by exactly two hours")
    if len(x) != len(y) or len(history.x) != len(history.y):
        raise ValueError("Context coordinates and values must align")

    outputs = {"TrendResidual": predict(x, y, q)}
    lag_hours = (now - history.epoch).total_seconds() / 3600
    for frame in FRAMES:
        # Evaluate a prior learned solely from historical context.
        points = prior_coordinates(np.vstack([x, q]), frame, lag_hours)
        prior = predict(history.x, history.y, points)
        at_observations, at_queries = prior[:len(x)], prior[len(x):]
        # Correct that prior with current context innovations, never targets.
        innovation = y - at_observations
        outputs[f"Persistence_{frame}"] = at_queries
        outputs[f"Innovation_{frame}"] = at_queries + predict(x, innovation, q)

    if not all(p.shape == (len(q),) and np.isfinite(p).all()
               for p in outputs.values()):
        raise RuntimeError("Non-finite or malformed prediction")
    return outputs


def blend(static: np.ndarray, dynamic: np.ndarray, alpha: float) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError("Blend weight must lie in [0, 1]")
    return (1 - alpha) * static + alpha * dynamic


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    errors = prediction - truth
    denom = np.sum((truth - truth.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.mean(np.abs(errors))),
        "bias": float(np.mean(errors)),
        "r2": float(1 - np.sum(errors ** 2) / denom) if denom > 0 else np.nan,
        "negative_fraction": float(np.mean(prediction < 0)),
    }


def scan_day(multi, day: str, data: Path, predict: Predictor):
    """Reuse original seed and split protocol; keep only past context in state."""
    multi.DATA = data
    history: dict[tuple[str, int], History] = {}
    for epoch, region, budget, x, y, q, truth in multi.cases(day):
        now = epoch_time(epoch)
        key = (region, budget)
        previous = history.get(key)
        if previous is not None and now <= previous.epoch:
            raise RuntimeError(f"Non-increasing epochs: {epoch}, {key}")
        history[key] = History(now, x.copy(), y.copy())
        if not valid_history(previous, now):
            continue
        assert previous is not None
        outputs = candidates(x, y, q, previous, now, predict)
        yield {
            "date": day, "epoch": epoch, "region": region,
            "context": budget, "queries": len(truth),
            "previous_epoch": previous.epoch.isoformat(),
            "prior_context": len(previous.y),
        }, truth, outputs


def calibration_rows(cases):
    for key, truth, outputs in cases:
        for frame in FRAMES:
            for alpha in ALPHAS:
                pred = blend(outputs["TrendResidual"], outputs[f"Innovation_{frame}"], alpha)
                yield {**key, "frame": frame, "alpha": alpha, **metrics(truth, pred)}


def select_configuration(calibration: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    if calibration.empty:
        raise RuntimeError("No eligible paired calibration cases")
    summary = (calibration.groupby(["context", "frame", "alpha"], as_index=False)
               .agg(rmse=("rmse", "mean"), cases=("rmse", "size")))
    selected = {}
    for budget in BUDGETS:
        group = summary[summary["context"] == budget]
        if len(group) != len(FRAMES) * len(ALPHAS) or group["cases"].nunique() != 1:
            raise RuntimeError(f"Incomplete calibration comparison: {budget}")
        # Exact ties prefer less temporal influence, then deterministic frame order.
        row = group.sort_values(["rmse", "alpha", "frame"]).iloc[0]
        selected[budget] = {"frame": str(row.frame), "alpha": float(row.alpha),
                            "calibration_rmse": float(row.rmse), "cases": int(row.cases)}
    return selected, summary


def evaluation_rows(cases, selected: dict, condition: str):
    for key, truth, outputs in cases:
        config = selected[key["context"]]
        models = dict(outputs)
        models["CausalTemporalFusion"] = blend(
            outputs["TrendResidual"], outputs[f"Innovation_{config['frame']}"], config["alpha"]
        )
        for name, pred in models.items():
            yield {**key, "condition": condition, "model": name, **metrics(truth, pred)}


def write_summaries(results: pd.DataFrame, out: Path) -> None:
    if results.empty:
        raise RuntimeError("No paired test cases")
    results.to_csv(out / "results.csv", index=False)
    keys = ["context", "model"]
    for name, group in {
        "overall": keys,
        "daily": ["date"] + keys,
        "condition": ["condition"] + keys,
        "regional": ["region"] + keys,
    }.items():
        table = (results.groupby(group, as_index=False)
                 .agg(rmse=("rmse", "mean"), mae=("mae", "mean"),
                      bias=("bias", "mean"), r2=("r2", "mean"),
                      negative_fraction=("negative_fraction", "mean"),
                      cases=("rmse", "size"), queries=("queries", "sum")))
        table.to_csv(out / f"{name}_summary.csv", index=False)
    paired = results.pivot(index=["date", "epoch", "region", "context"],
                           columns="model", values="rmse").reset_index()
    baseline = paired["TrendResidual"]
    paired["fusion_improvement_pct"] = (
        100 * (baseline - paired["CausalTemporalFusion"]) / baseline.replace(0, np.nan)
    )
    paired["fusion_win"] = paired["CausalTemporalFusion"] < baseline
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    print("\nMATCHED-CASE OVERALL RESULTS")
    print(pd.read_csv(out / "overall_summary.csv").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-data", type=Path, default=Path("out/gnss/real_los"))
    parser.add_argument("--validation-data", type=Path, default=Path("out/gnss/independent_observations"))
    parser.add_argument("--out", type=Path, default=Path("out/gnss/spatiotemporal_reconstruction"))
    parser.add_argument("--development-only", action="store_true",
                        help="Calibrate on May 10 and test May 11 only")
    args = parser.parse_args()

    # Import only for real experiments; pure functions are CPU-testable independently.
    from atlas import multiscale_reconstruction as multi

    days = {"2024-05-11": DATES["2024-05-11"]} if args.development_only else DATES
    paths = {CALIBRATION_DATE: args.development_data, **{
        day: args.development_data if day == "2024-05-11" else args.validation_data for day in days
    }}
    missing = [
        str(root / f"observations_{day}T{hour:02d}-00-00.csv")
        for day, root in paths.items() for hour in range(0, 24, 2)
        if not (root / f"observations_{day}T{hour:02d}-00-00.csv").is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing snapshots:\n" + "\n".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)

    def predict(x, y, q):
        return multi.predict(x, y, q, [CONFIG])["TrendResidual_L1200_N0.1"]

    def scan(day):
        for key, truth, outputs in scan_day(multi, day, paths[day], predict):
            print(day, key["epoch"], key["region"], key["context"], flush=True)
            yield key, truth, outputs

    print("CALIBRATION:", CALIBRATION_DATE, flush=True)
    calibration = pd.DataFrame(calibration_rows(scan(CALIBRATION_DATE)))
    selected, summary = select_configuration(calibration)
    calibration.to_csv(args.out / "calibration_results.csv", index=False)
    summary.to_csv(args.out / "calibration_summary.csv", index=False)
    (args.out / "configuration.json").write_text(json.dumps({
        "calibration_date": CALIBRATION_DATE, "lag_hours": 2,
        "current_context_budgets": BUDGETS, "prior_context_budgets": BUDGETS,
        "spatial_scale_km": CONFIG[0], "spatial_nugget": CONFIG[1],
        "seed": multi.SEED, "region_radius_km": multi.RADIUS,
        "selected": selected, "evaluation_dates": days,
    }, indent=2) + "\n")
    print("FROZEN CONFIGURATION:", selected, flush=True)

    running = []
    for day, condition in days.items():
        print("\nEVALUATION:", day, condition, flush=True)
        rows = list(evaluation_rows(scan(day), selected, condition))
        if not rows:
            raise RuntimeError(f"No matched temporal cases for {day}")
        running.extend(rows)
        write_summaries(pd.DataFrame(running), args.out)
    print("\nBENCHMARK COMPLETE:", len(running), "model-case evaluations")
    print("SAVED:", args.out)


if __name__ == "__main__":
    main()

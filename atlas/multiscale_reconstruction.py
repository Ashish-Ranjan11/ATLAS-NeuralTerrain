from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spherical_xyz,
    arc_distance,
    spatial_baselines,
    evaluate,
)
from atlas.relational_gnss import read_epoch

DATA = Path("out/gnss/real_los")
OUT = Path("out/gnss/multiscale_reconstruction")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RADIUS = 750
BUDGETS = (500, 3500)
REGIONS = {
    "Europe": (50, 10),
    "North_America": (40, -100),
    "East_Asia": (35, 120),
}

CONFIGS = list(product(
    (200, 600, 1200),
    (0.01, 0.10)
))


def spatial_basis(x):
    a, b, c = x.T

    return np.column_stack([
        np.ones(len(x)),
        a, b, c,
        a * b,
        a * c,
        b * c,
        a * a - b * b,
        3 * c * c - 1,
    ])


def fit_background(x, y, q, ridge=0.05):
    A = spatial_basis(x)
    B = spatial_basis(q)

    regularizer = np.eye(A.shape[1]) * ridge
    regularizer[0, 0] = 0

    n = len(x)

    beta = np.linalg.solve(
        A.T @ A / n + regularizer,
        A.T @ y / n
    )

    return A @ beta, B @ beta


def neighborhood(x, q, k=16):
    tree = cKDTree(x)

    chord, idx = tree.query(q, k=k)
    distance = arc_distance(chord)

    points = x[idx]

    pairwise = arc_distance(
        np.linalg.norm(
            points[:, :, None, :]
            - points[:, None, :, :],
            axis=-1
        )
    )

    return idx, distance, pairwise


def kriging_weights(distance, pairwise, scale, nugget):
    n, k = distance.shape

    A = np.ones((n, k + 1, k + 1))

    A[:, :k, :k] = np.exp(-pairwise / scale)
    A[:, :k, :k] += nugget * np.eye(k)
    A[:, k, k] = 0

    b = np.ones((n, k + 1))
    b[:, :k] = np.exp(-distance / scale)

    solution = np.linalg.solve(
        A, b[..., None]
    ).squeeze(-1)

    return solution[:, :k]


def predict(x, y, q, configs):
    context_trend, query_trend = fit_background(x, y, q)

    residuals = y - context_trend

    idx, distance, pairwise = neighborhood(x, q)

    predictions = {
        "GlobalTrend": query_trend
    }

    for scale, nugget in configs:
        weights = kriging_weights(
            distance, pairwise, scale, nugget
        )

        key = f"L{scale}_N{nugget}"

        predictions[f"CalibratedKriging_{key}"] = (
            weights * y[idx]
        ).sum(axis=1)

        predictions[f"TrendResidual_{key}"] = (
            query_trend
            + (weights * residuals[idx]).sum(axis=1)
        )

    return predictions


def cases(day):
    rng = np.random.default_rng(SEED)

    files = sorted(
        DATA.glob(f"observations_{day}T*.csv")
    )

    if len(files) != 12:
        raise RuntimeError(
            f"Expected 12 snapshots for {day}, got {len(files)}"
        )

    for path in files:
        x, y, sites, sats, features = read_epoch(path)

        hour = int(
            path.stem.split("T")[-1].split("-")[0]
        )

        for region, (lat, lon) in REGIONS.items():
            center = spherical_xyz(
                np.array([lat]),
                np.array([lon + 15 * hour])
            )[0]

            distance = arc_distance(
                np.linalg.norm(x - center, axis=1)
            )

            inside = np.flatnonzero(distance <= RADIUS)
            outside = np.flatnonzero(distance > RADIUS)

            if len(inside) < 100:
                continue

            if len(outside) < max(BUDGETS):
                continue

            q = rng.choice(
                inside,
                min(1000, len(inside)),
                replace=False
            )

            order = rng.permutation(outside)

            for budget in BUDGETS:
                c = order[:budget]

                assert not np.intersect1d(c, q).size

                yield (
                    path.stem, region, budget,
                    x[c], y[c], x[q], y[q]
                )


def calibrate():
    rows = []

    for epoch, region, budget, x, y, q, truth in cases(
        "2024-05-10"
    ):
        predictions = predict(x, y, q, CONFIGS)

        for name, pred in predictions.items():
            if name == "GlobalTrend":
                continue

            rows.append({
                "epoch": epoch,
                "region": region,
                "context": budget,
                "model": name,
                **evaluate(truth, pred)
            })

        print(
            "Calibration:", epoch, region, budget,
            flush=True
        )

    frame = pd.DataFrame(rows)

    frame.to_csv(
        OUT / "calibration_results.csv",
        index=False
    )

    summary = (
        frame.groupby(["context", "model"])
        [["rmse", "mae"]]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        OUT / "calibration_summary.csv",
        index=False
    )

    selected = {}

    for budget in BUDGETS:
        selected[budget] = {}

        for family in [
            "CalibratedKriging",
            "TrendResidual"
        ]:
            subset = summary[
                (summary["context"] == budget)
                & summary["model"].str.startswith(family)
            ]

            best = subset.sort_values("rmse").iloc[0]

            selected[budget][family] = best["model"]

    print("\nSelected configurations:")
    print(selected)

    return selected


def run(selected):
    rows = []

    for epoch, region, budget, x, y, q, truth in cases(
        "2024-05-11"
    ):
        predictions = spatial_baselines(x, y, q)

        candidate_names = selected[budget]

        configs = [
            (scale, nugget)
            for scale, nugget in CONFIGS
            if any(
                name.endswith(f"L{scale}_N{nugget}")
                for name in candidate_names.values()
            )
        ]

        candidates = predict(x, y, q, configs)

        predictions["GlobalTrend"] = candidates["GlobalTrend"]

        for family, name in candidate_names.items():
            predictions[family] = candidates[name]

        nearest, _ = cKDTree(x).query(q)
        nearest = arc_distance(nearest)

        print("\n", epoch, region, budget)

        for name, pred in predictions.items():
            metrics = evaluate(truth, pred)

            rows.append({
                "epoch": epoch,
                "region": region,
                "context": budget,
                "queries": len(truth),
                "model": name,
                "configuration": candidate_names.get(
                    name, "fixed"
                ),
                "median_distance_km": float(
                    np.median(nearest)
                ),
                "negative_fraction": float(
                    np.mean(pred < 0)
                ),
                **metrics
            })

            print(
                f"{name:24s} | "
                f"RMSE={metrics['rmse']:.5f} | "
                f"MAE={metrics['mae']:.5f} | "
                f"R2={metrics['r2']:.5f}"
            )

    frame = pd.DataFrame(rows)

    frame.to_csv(
        OUT / "results.csv",
        index=False
    )

    summary = (
        frame.groupby(["context", "model"])
        [["rmse", "mae", "r2"]]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        OUT / "summary.csv",
        index=False
    )

    regional = (
        frame.groupby(["region", "context", "model"])
        [["rmse", "mae", "r2"]]
        .mean()
        .reset_index()
    )

    regional.to_csv(
        OUT / "regional_summary.csv",
        index=False
    )

    previous = Path(
        "out/gnss/coverage_generalization/results.csv"
    )

    if previous.exists():
        old = pd.read_csv(previous)

        keys = [
            "epoch", "region", "context", "model"
        ]

        paired = frame.merge(
            old,
            on=keys,
            suffixes=("_new", "_old")
        )

        expected = len(frame[
            frame["model"].isin(["IDW", "Local Kriging"])
        ])

        print("\nBaseline reproducibility check")
        print("Matched records:", len(paired), "/", expected)

        if len(paired):
            delta = np.abs(
                paired["rmse_new"] - paired["rmse_old"]
            )

            print("Maximum RMSE difference:", delta.max())

            if len(paired) != expected or delta.max() > 1e-5:
                print("WARNING: Previous splits may differ.")

    print("\nMULTISCALE RECONSTRUCTION RESULTS")
    print(summary.to_string(index=False))

    print("\nREGIONAL RESULTS")
    print(regional.to_string(index=False))

    print("\nEvaluation records:", len(frame))
    print("Saved:", OUT)


if __name__ == "__main__":
    selected = calibrate()
    run(selected)

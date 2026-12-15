from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spherical_xyz,
    arc_distance,
    evaluate
)

from atlas.graph_neural_field import Atlas

from atlas.relational_gnss import (
    ResidualGNSSNetwork,
    read_epoch,
    build
)

DATA = Path("out/gnss/real_los")
OUT = Path("out/gnss/coverage_generalization")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RADIUS = 750
BUDGETS = [500, 3500]

REGIONS = {
    "Europe": (50, 10),
    "North_America": (40, -100),
    "East_Asia": (35, 120)
}

torch.set_num_threads(2)


def restore(model, path):

    model.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    return model.eval()


def load_models():

    direct = restore(
        Atlas("graph"),
        "out/gnss/direct_training/GNSS_Direct_seed42.pt"
    )

    spatial = restore(
        ResidualGNSSNetwork(False),
        "out/gnss/relational/SpatialResidualGNN_seed42.pt"
    )

    relational = restore(
        ResidualGNSSNetwork(True),
        "out/gnss/relational/RelationalResidualGNN_seed42.pt"
    )

    return direct, spatial, relational


def run():

    files = sorted(
        DATA.glob("observations_2024-05-11T*.csv")
    )

    assert len(files) == 12, "Expected 12 snapshots"

    direct, spatial, relational = load_models()

    rng = np.random.default_rng(SEED)

    results = []
    distance_results = []
    audit = []

    for path in files:

        data = read_epoch(path)

        x, y, sites, sats, features = data

        hour = int(
            path.stem.split("T")[-1].split("-")[0]
        )

        print(
            "\nSnapshot:", path.stem,
            "| Observations:", len(y),
            flush=True
        )

        for region, (lat, lon) in REGIONS.items():

            center = spherical_xyz(
                np.array([lat]),
                np.array([lon + 15 * hour])
            )[0]

            distance = arc_distance(
                np.linalg.norm(x - center, axis=1)
            )

            inside = np.flatnonzero(
                distance <= RADIUS
            )

            outside = np.flatnonzero(
                distance > RADIUS
            )

            eligible = (
                len(inside) >= 100
                and len(outside) >= max(BUDGETS)
            )

            audit.append({
                "epoch": path.stem,
                "region": region,
                "radius_km": RADIUS,
                "inside": len(inside),
                "outside": len(outside),
                "evaluated": eligible
            })

            if not eligible:

                print(
                    "Skipped:", region,
                    "| Inside:", len(inside),
                    "| Outside:", len(outside)
                )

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
                assert np.all(distance[c] > RADIUS)
                assert np.all(distance[q] <= RADIUS)

                batch, _, mu, sigma, predictions = build(
                    data, c, q
                )

                nearest, _ = cKDTree(x[c]).query(x[q])

                nearest = arc_distance(nearest)

                with torch.no_grad():

                    predictions["GNSS_Direct"] = (
                        direct(batch)[0]
                        .numpy().ravel() * sigma + mu
                    )

                    predictions["SpatialResidualGNN"] = (
                        spatial(batch)
                        .numpy().ravel() * sigma + mu
                    )

                    predictions["RelationalResidualGNN"] = (
                        relational(batch)
                        .numpy().ravel() * sigma + mu
                    )

                print(
                    "\n", region,
                    "| Context:", budget,
                    "| Queries:", len(q),
                    "| Median distance:",
                    round(float(np.median(nearest)), 2),
                    "km"
                )

                for model, pred in predictions.items():

                    metrics = evaluate(y[q], pred)

                    results.append({
                        "epoch": path.stem,
                        "region": region,
                        "model": model,
                        "seed": SEED,
                        "radius_km": RADIUS,
                        "context": budget,
                        "queries": len(q),
                        "median_distance_km":
                            float(np.median(nearest)),
                        **metrics
                    })

                    print(
                        f"{model:24s} | "
                        f"RMSE={metrics['rmse']:.4f} | "
                        f"MAE={metrics['mae']:.4f} | "
                        f"R2={metrics['r2']:.4f}",
                        flush=True
                    )

                    for low, high in [
                        (0, 100),
                        (100, 500),
                        (500, np.inf)
                    ]:

                        mask = (
                            (nearest >= low)
                            & (nearest < high)
                        )

                        if not mask.any():
                            continue

                        error = pred[mask] - y[q][mask]

                        distance_results.append({
                            "epoch": path.stem,
                            "region": region,
                            "model": model,
                            "context": budget,
                            "distance_band":
                                f"{low}-{high}",
                            "count": int(mask.sum()),
                            "squared_error":
                                float(np.sum(error ** 2)),
                            "absolute_error":
                                float(np.sum(np.abs(error)))
                        })

                pd.DataFrame(results).to_csv(
                    OUT / "results.csv",
                    index=False
                )

    pd.DataFrame(audit).to_csv(
        OUT / "coverage_audit.csv",
        index=False
    )

    if not results:
        raise RuntimeError("No eligible geographical splits")

    frame = pd.DataFrame(results)

    summary = (
        frame.groupby(["context", "model"])
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            r2=("r2", "mean"),
            evaluations=("rmse", "size")
        )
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

    bands = (
        pd.DataFrame(distance_results)
        .groupby([
            "context",
            "distance_band",
            "model"
        ])[[
            "count",
            "squared_error",
            "absolute_error"
        ]]
        .sum()
        .reset_index()
    )

    bands["rmse"] = np.sqrt(
        bands["squared_error"] / bands["count"]
    )

    bands["mae"] = (
        bands["absolute_error"] / bands["count"]
    )

    bands.to_csv(
        OUT / "distance_summary.csv",
        index=False
    )

    print("\nCOVERAGE GENERALIZATION RESULTS")
    print(summary.to_string(index=False))

    print("\nREGIONAL RESULTS")
    print(regional.to_string(index=False))

    print("\nDISTANCE-CONDITIONED RESULTS")
    print(bands[[
        "context", "distance_band",
        "model", "count", "rmse"
    ]].to_string(index=False))

    print("\nTotal evaluations:", len(frame))
    print("Results saved:", OUT)


if __name__ == "__main__":
    run()

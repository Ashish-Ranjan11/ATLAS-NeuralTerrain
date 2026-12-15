from pathlib import Path

import numpy as np
import pandas as pd
import torch

from atlas import multiscale_reconstruction as multi

from atlas.coverage_aware_fusion import (
    FusionGate,
    load_encoder,
    collect,
    infer,
)

from atlas.spatial_baselines import evaluate

DATA = Path("out/gnss/independent_observations")
CHECKPOINTS = Path("out/gnss/coverage_aware_fusion")
OUT = Path("out/gnss/independent_validation")

DATES = {
    "2024-03-17": "reference",
    "2024-03-24": "storm_period",
    "2024-10-10": "storm_period",
    "2024-10-13": "reference",
}

torch.set_num_threads(2)


def preflight():

    missing = []

    for day in DATES:

        for hour in range(0, 24, 2):

            path = DATA / (
                f"observations_{day}T{hour:02d}-00-00.csv"
            )

            if not path.is_file():
                missing.append(str(path))
                continue

            if pd.read_csv(path, nrows=1).empty:
                missing.append(f"Empty snapshot: {path}")

    required = [
        CHECKPOINTS / "geometry_fusion.pt",
        CHECKPOINTS / "graph_fusion.pt",
        CHECKPOINTS / "configuration.json",
        Path(
            "out/gnss/direct_training/"
            "GNSS_Direct_seed42.pt"
        ),
    ]

    missing.extend(
        str(p) for p in required
        if not p.is_file()
    )

    if missing:
        raise RuntimeError(
            "Missing or empty inputs:\n"
            + "\n".join(missing)
        )

    print("All required inputs verified.")


def restore_gate(name):

    checkpoint = torch.load(
        CHECKPOINTS / f"{name}_fusion.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = FusionGate(checkpoint["features"])

    model.load_state_dict(checkpoint["model"])
    model.eval()

    trained = (
        model,
        checkpoint["center"],
        checkpoint["scale"],
    )

    return trained, checkpoint["fixed_weights"]


def run():

    preflight()

    OUT.mkdir(parents=True, exist_ok=True)

    multi.DATA = DATA

    encoder = load_encoder()

    geometry, fixed = restore_gate("geometry")
    graph, graph_fixed = restore_gate("graph")

    assert fixed == graph_fixed

    rows = []
    point_rows = []
    coverage = []

    for day, condition in DATES.items():

        print("\nIndependent date:", day)
        print("Condition:", condition)

        records = collect(day, encoder)

        coverage.append({
            "date": day,
            "condition": condition,
            "evaluated_cases": len(records),
            "possible_cases": 72,
        })

        for r in records:

            budget = r["budget"]

            truth = r["truth"].numpy()
            kpred = r["kriging"].numpy()
            tpred = r["trend"].numpy()

            gp, ga = infer(
                r, "geometry", geometry, fixed
            )

            hp, ha = infer(
                r, "graph", graph, fixed
            )

            candidates = {
                **r["baseline"],
                "CalibratedKriging": kpred,
                "TrendResidual": tpred,
                "FixedFusion": (
                    (1 - fixed[budget]) * kpred
                    + fixed[budget] * tpred
                ),
                "GeometryAwareFusion": gp,
                "GraphConditionedFusion": hp,
            }

            for name, pred in candidates.items():

                assert np.isfinite(pred).all()

                metrics = evaluate(truth, pred)

                rows.append({
                    "date": day,
                    "condition": condition,
                    "epoch": r["epoch"],
                    "region": r["region"],
                    "context": budget,
                    "model": name,
                    "queries": len(truth),
                    **metrics,
                })

                print(
                    r["epoch"],
                    r["region"],
                    budget,
                    name,
                    f"RMSE={metrics['rmse']:.5f}",
                    flush=True,
                )

            point_rows.append(pd.DataFrame({
                "date": day,
                "condition": condition,
                "epoch": r["epoch"],
                "region": r["region"],
                "context": budget,
                "nearest_km": r["nearest"],
                "truth": truth,
                "geometry_weight": ga,
                "graph_weight": ha,
                **candidates,
            }))

        pd.DataFrame(rows).to_csv(
            OUT / "results.csv", index=False
        )

    results = pd.DataFrame(rows)

    points = pd.concat(
        point_rows, ignore_index=True
    )

    points.to_csv(
        OUT / "predictions.csv", index=False
    )

    pd.DataFrame(coverage).to_csv(
        OUT / "coverage_audit.csv", index=False
    )

    summaries = {
        "overall": ["context", "model"],
        "daily": ["date", "context", "model"],
        "condition": [
            "condition", "context", "model"
        ],
        "regional": [
            "region", "context", "model"
        ],
    }

    for name, keys in summaries.items():

        summary = (
            results.groupby(keys)
            .agg(
                rmse=("rmse", "mean"),
                mae=("mae", "mean"),
                r2=("r2", "mean"),
                cases=("rmse", "size"),
                queries=("queries", "sum"),
            )
            .reset_index()
        )

        summary.to_csv(
            OUT / f"{name}_summary.csv",
            index=False
        )

        print(f"\n{name.upper()} SUMMARY")
        print(summary.to_string(index=False))

    paired = results.pivot(
        index=["date", "epoch", "region", "context"],
        columns="model",
        values="rmse",
    ).reset_index()

    for model in [
        "TrendResidual",
        "GraphConditionedFusion",
        "GeometryAwareFusion",
    ]:

        baseline = paired["CalibratedKriging"]

        paired[f"{model}_improvement_pct"] = (
            100 * (baseline - paired[model])
            / baseline.replace(0, np.nan)
        )

        paired[f"{model}_win"] = (
            paired[model] < baseline
        )

    paired.to_csv(
        OUT / "paired_comparisons.csv",
        index=False
    )

    print("\nTOTAL EVALUATIONS:", len(results))
    print("QUERY RECORDS:", len(points))
    print("SAVED:", OUT)


if __name__ == "__main__":
    run()

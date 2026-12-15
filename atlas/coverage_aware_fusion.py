import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    arc_distance,
    evaluate,
    spatial_baselines,
)

from atlas.temporal_generalization import prepare
from atlas.graph_neural_field import Atlas

from atlas.multiscale_reconstruction import (
    cases,
    predict,
)

OUT = Path("out/gnss/coverage_aware_fusion")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
STEPS = 300
BUDGETS = (500, 3500)

torch.set_num_threads(2)


# Configurations selected in the earlier calibration.
# These remain frozen throughout this experiment.

EXPERTS = {
    500: {
        "kriging": (1200, 0.01),
        "trend": (1200, 0.1),
    },
    3500: {
        "kriging": (1200, 0.1),
        "trend": (1200, 0.1),
    },
}


def tensor(x):
    return torch.as_tensor(
        x, dtype=torch.float32
    )


def load_encoder():

    graph = Atlas("graph")

    graph.load_state_dict(
        torch.load(
            "out/gnss/direct_training/"
            "GNSS_Direct_seed42.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    graph.eval()

    for parameter in graph.parameters():
        parameter.requires_grad_(False)

    return graph


def statistical_experts(x, y, q, budget):

    config = EXPERTS[budget]

    configs = list(dict.fromkeys([
        config["kriging"],
        config["trend"],
    ]))

    predictions = predict(
        x, y, q, configs
    )

    scale, nugget = config["kriging"]

    kriging = predictions[
        f"CalibratedKriging_L{scale}_N{nugget}"
    ]

    scale, nugget = config["trend"]

    trend = predictions[
        f"TrendResidual_L{scale}_N{nugget}"
    ]

    return kriging, trend


def geometry_features(x, y, q, kpred, tpred, budget):

    tree = cKDTree(x)

    chord, idx = tree.query(q, k=16)

    distance = arc_distance(chord)

    sigma = max(float(y.std()), 1.0)
    mu = float(y.mean())

    weights = 1 / np.maximum(
        distance, 1.0
    ) ** 2

    weights /= weights.sum(
        axis=1, keepdims=True
    )

    local = y[idx]

    local_mean = (
        weights * local
    ).sum(axis=1)

    local_std = np.sqrt(
        (
            weights
            * (local - local_mean[:, None]) ** 2
        ).sum(axis=1)
    )

    # Directions projected onto the query tangent plane.
    neighbors = x[idx]

    projection = (
        neighbors * q[:, None, :]
    ).sum(axis=-1, keepdims=True)

    tangent = (
        neighbors
        - projection * q[:, None, :]
    )

    norm = np.linalg.norm(
        tangent,
        axis=-1,
        keepdims=True
    )

    direction = tangent / np.maximum(
        norm, 1e-8
    )

    imbalance = np.linalg.norm(
        (
            direction * weights[..., None]
        ).sum(axis=1),
        axis=1
    )

    features = np.column_stack([
        q,
        np.log1p(distance[:, 0] / 100),
        np.log1p(distance.mean(axis=1) / 100),
        np.log1p(distance[:, -1] / 100),
        local_std / sigma,
        (local_mean - mu) / sigma,
        imbalance,
        (kpred - mu) / sigma,
        (tpred - mu) / sigma,
        (tpred - kpred) / sigma,
        np.abs(tpred - kpred) / sigma,
        np.full(
            len(q),
            np.log(budget / 500)
        ),
    ])

    assert np.isfinite(features).all()

    return features, distance[:, 0]


def graph_features(graph, x, y, q):

    n = len(x)

    coordinates = np.concatenate(
        [x, q], axis=0
    )

    # Query values are deliberately unavailable.
    values = np.concatenate([
        y,
        np.zeros(len(q)),
    ])

    context = np.arange(n)

    query = np.arange(
        n, n + len(q)
    )

    batch, _, _ = prepare(
        coordinates,
        values,
        context,
        query,
    )

    with torch.no_grad():

        h = graph.encoder(
            batch["x"],
            batch["y"],
            batch["edges"],
        )

        local = (
            h[batch["indices"]]
            * batch["weights"].unsqueeze(-1)
        ).sum(dim=1)

    return local.numpy()


def collect(day, graph):

    records = []

    for epoch, region, budget, x, y, q, truth in cases(day):

        kpred, tpred = statistical_experts(
            x, y, q, budget
        )

        geometry, nearest = geometry_features(
            x, y, q,
            kpred, tpred, budget
        )

        embedding = graph_features(
            graph, x, y, q
        )

        baseline = spatial_baselines(
            x, y, q
        )

        records.append({
            "epoch": epoch,
            "region": region,
            "budget": budget,
            "geometry": tensor(geometry),
            "graph": tensor(
                np.column_stack([
                    geometry, embedding
                ])
            ),
            "kriging": tensor(kpred),
            "trend": tensor(tpred),
            "truth": tensor(truth),
            "nearest": nearest,
            "baseline": baseline,
        })

        print(
            "Prepared:", epoch,
            region, budget,
            "| Queries:", len(truth),
            flush=True,
        )

    if not records:
        raise RuntimeError(
            f"No evaluation cases for {day}"
        )

    return records


def fixed_weights(records):

    selected = {}

    for budget in BUDGETS:

        subset = [
            r for r in records
            if r["budget"] == budget
        ]

        if not subset:
            raise RuntimeError(
                f"No calibration data for {budget}"
            )

        best_score = float("inf")
        best_alpha = 0.5

        for alpha in np.linspace(0, 1, 101):

            errors = []

            for r in subset:

                prediction = (
                    (1 - alpha) * r["kriging"]
                    + alpha * r["trend"]
                )

                rmse = torch.sqrt(
                    (
                        (prediction - r["truth"]) ** 2
                    ).mean()
                ).item()

                errors.append(rmse)

            score = float(np.mean(errors))

            if score < best_score:

                best_score = score
                best_alpha = float(alpha)

        selected[budget] = best_alpha

        print(
            "Fixed fusion:",
            budget,
            "| Trend weight:", best_alpha,
            "| Calibration RMSE:",
            round(best_score, 6),
        )

    return selected


class FusionGate(nn.Module):

    def __init__(self, features):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(features, 24),
            nn.SiLU(),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )

        nn.init.zeros_(
            self.network[-1].weight
        )

        nn.init.zeros_(
            self.network[-1].bias
        )

    def forward(self, x, prior):

        alpha = torch.sigmoid(
            self.network(x).squeeze(-1)
            + prior
        )

        return alpha


def train_gate(records, key, fixed):

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    features = torch.cat([
        r[key] for r in records
    ])

    center = features.mean(dim=0)

    scale = features.std(
        dim=0, unbiased=False
    ).clamp_min(1e-5)

    model = FusionGate(
        features.shape[1]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001,
    )

    losses = []

    model.train()

    for step in range(STEPS):

        r = records[
            int(rng.integers(len(records)))
        ]

        x = (
            (r[key] - center) / scale
        ).clamp(-10, 10)

        initial = np.clip(
            fixed[r["budget"]],
            0.05, 0.95
        )

        prior = float(
            np.log(initial / (1 - initial))
        )

        alpha = model(x, prior)

        prediction = (
            (1 - alpha) * r["kriging"]
            + alpha * r["trend"]
        )

        loss = torch.sqrt(
            ((prediction - r["truth"]) ** 2).mean()
            + 1e-8
        )

        # Mild regularization toward fixed fusion.
        loss = loss + 0.05 * (
            (alpha - initial) ** 2
        ).mean()

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        losses.append(loss.item())

        if (step + 1) % 50 == 0:

            print(
                key,
                f"| Step {step+1}/{STEPS}",
                "| Mean recent loss:",
                round(np.mean(losses[-50:]), 6),
                flush=True,
            )

    model.eval()

    torch.save({
        "model": model.state_dict(),
        "center": center,
        "scale": scale,
        "features": features.shape[1],
        "fixed_weights": fixed,
    }, OUT / f"{key}_fusion.pt")

    return model, center, scale


def infer(r, key, trained, fixed):

    model, center, scale = trained

    initial = np.clip(
        fixed[r["budget"]],
        0.05, 0.95
    )

    prior = float(
        np.log(initial / (1 - initial))
    )

    x = (
        (r[key] - center) / scale
    ).clamp(-10, 10)

    with torch.no_grad():

        alpha = model(x, prior)

        prediction = (
            (1 - alpha) * r["kriging"]
            + alpha * r["trend"]
        )

    return prediction.numpy(), alpha.numpy()


def run():

    graph = load_encoder()

    print("\nCALIBRATION DATA")

    calibration = collect(
        "2024-05-10", graph
    )

    fixed = fixed_weights(calibration)

    geometry = train_gate(
        calibration, "geometry", fixed
    )

    graph_gate = train_gate(
        calibration, "graph", fixed
    )

    print("\nDEVELOPMENT EVALUATION")

    development = collect(
        "2024-05-11", graph
    )

    rows = []
    point_rows = []

    for r in development:

        budget = r["budget"]

        kpred = r["kriging"].numpy()
        tpred = r["trend"].numpy()
        truth = r["truth"].numpy()

        gp, ga = infer(
            r, "geometry", geometry, fixed
        )

        hp, ha = infer(
            r, "graph", graph_gate, fixed
        )

        alpha = fixed[budget]

        predictions = {
            **r["baseline"],
            "CalibratedKriging": kpred,
            "TrendResidual": tpred,
            "FixedFusion": (
                (1 - alpha) * kpred
                + alpha * tpred
            ),
            "GeometryAwareFusion": gp,
            "GraphConditionedFusion": hp,
        }

        print(
            "\n", r["epoch"],
            r["region"], budget,
        )

        for name, pred in predictions.items():

            metrics = evaluate(truth, pred)

            rows.append({
                "epoch": r["epoch"],
                "region": r["region"],
                "context": budget,
                "model": name,
                "queries": len(truth),
                **metrics,
            })

            print(
                f"{name:24s} | "
                f"RMSE={metrics['rmse']:.5f} | "
                f"MAE={metrics['mae']:.5f}"
            )

        point_rows.append(pd.DataFrame({
            "epoch": r["epoch"],
            "region": r["region"],
            "context": budget,
            "nearest_km": r["nearest"],
            "truth": truth,
            "geometry_weight": ga,
            "graph_weight": ha,
            **predictions,
        }))

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "results.csv",
        index=False
    )

    pd.concat(
        point_rows,
        ignore_index=True
    ).to_csv(
        OUT / "predictions.csv",
        index=False
    )

    summary = (
        results.groupby(["context", "model"])
        [["rmse", "mae", "r2"]]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        OUT / "summary.csv",
        index=False
    )

    regional = (
        results.groupby(
            ["region", "context", "model"]
        )[["rmse", "mae", "r2"]]
        .mean()
        .reset_index()
    )

    regional.to_csv(
        OUT / "regional_summary.csv",
        index=False
    )

    previous = Path(
        "out/gnss/multiscale_reconstruction/results.csv"
    )

    if previous.exists():

        old = pd.read_csv(previous)

        paired = results.merge(
            old,
            on=[
                "epoch", "region",
                "context", "model",
            ],
            suffixes=("_new", "_old"),
        )

        difference = (
            paired["rmse_new"]
            - paired["rmse_old"]
        ).abs()

        print("\nREPRODUCIBILITY")
        print("Matched:", len(paired))
        print("Maximum difference:", difference.max())

        # Small differences can arise from float32 conversion.
        if (
            len(paired) != 192
            or difference.max() > 1e-5
        ):
            print("WARNING: Check baseline alignment.")

    with (OUT / "configuration.json").open("w") as f:

        json.dump({
            "seed": SEED,
            "steps": STEPS,
            "fixed_weights": fixed,
            "training_date": "2024-05-10",
            "development_date": "2024-05-11",
            "experts": EXPERTS,
        }, f, indent=2)

    print("\nFINAL FUSION RESULTS")
    print(summary.to_string(index=False))

    print("\nREGIONAL RESULTS")
    print(regional.to_string(index=False))

    print("\nTotal evaluations:", len(results))
    print("Saved:", OUT)


if __name__ == "__main__":
    run()

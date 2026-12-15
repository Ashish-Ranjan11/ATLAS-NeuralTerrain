import csv
from pathlib import Path

import numpy as np
import torch

from torch import nn
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spatial_baselines, arc_distance, evaluate
)

from atlas.graph_neural_field import train_model

from atlas.temporal_generalization import (
    maps, coordinates, station_context,
    observation_split, prepare,
    training_episodes
)

OUT = Path("out/atlas_v2")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MODES = ["random", "region", "stations"]


# ----------------------------------------
# 1. CONTEXT-FITTED GLOBAL FIELD
# ----------------------------------------

def spatial_basis(x, degree=5):

    features = []

    for d in range(degree + 1):
        for a in range(d + 1):
            for b in range(d - a + 1):

                c = d - a - b

                features.append(
                    x[:, 0]**a
                    * x[:, 1]**b
                    * x[:, 2]**c
                )

    return np.column_stack(features)


def global_field(x, y, q):

    A = spatial_basis(x)
    B = spatial_basis(q)

    mu = y.mean()
    sigma = max(y.std(), 1e-8)

    target = (y - mu) / sigma

    # Ridge regularization.
    reg = np.eye(A.shape[1]) * 0.001
    reg[0, 0] = 0

    beta = np.linalg.solve(
        A.T @ A / len(x) + reg,
        A.T @ target / len(x)
    )

    return (B @ beta) * sigma + mu


# ----------------------------------------
# 2. GEOMETRICAL COVERAGE FEATURES
# ----------------------------------------

def geometry_features(x, y, q):

    tree = cKDTree(x)
    chord, idx = tree.query(q, k=8)

    distance = arc_distance(chord)

    # Typical spatial observation spacing.
    observed_d, _ = tree.query(x, k=9)

    reference = max(
        np.median(
            arc_distance(observed_d[:, -1])
        ), 1e-6
    )

    neighbors = x[idx]

    # Project neighbor directions onto the
    # tangent plane at each query location.
    dot = np.sum(
        neighbors * q[:, None, :],
        axis=-1,
        keepdims=True
    )

    tangent = neighbors - dot * q[:, None, :]

    tangent /= np.maximum(
        np.linalg.norm(
            tangent, axis=-1, keepdims=True
        ),
        1e-8
    )

    # High imbalance means observations
    # tend to lie on the same side.
    imbalance = np.linalg.norm(
        tangent.mean(axis=1),
        axis=-1
    )

    sigma = max(y.std(), 1e-8)

    variability = y[idx].std(axis=1) / sigma

    return np.column_stack([
        np.log1p(distance[:, 0] / reference),
        np.log1p(distance.mean(axis=1) / reference),
        imbalance,
        variability
    ])


# ----------------------------------------
# 3. THREE INDEPENDENT EXPERTS
# ----------------------------------------

def expert_predictions(model, x, values,
                       context, query):

    xc = x[context]
    yc = values[context]
    q = x[query]

    classical = spatial_baselines(
        xc, yc, q
    )

    kriging = classical["Local Kriging"]

    field = global_field(
        xc, yc, q
    )

    batch, mu, sigma = prepare(
        x, values, context, query
    )

    with torch.no_grad():

        graph, _, _, _ = model(batch)

    graph = graph.numpy().ravel() * sigma + mu

    experts = np.column_stack([
        kriging, field, graph
    ])

    geo = geometry_features(
        xc, yc, q
    )

    disagreement = np.column_stack([
        np.abs(kriging - field) / sigma,
        np.abs(kriging - graph) / sigma,
        np.abs(field - graph) / sigma
    ])

    features = np.column_stack([
        geo, disagreement
    ])

    assert np.isfinite(experts).all()
    assert np.isfinite(features).all()

    return experts, features, mu, sigma


# ----------------------------------------
# 4. LEARNED EXPERT FUSION
# ----------------------------------------

class FusionGate(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, features):

        return torch.softmax(
            self.network(features),
            dim=-1
        )


def tensor(x):

    return torch.as_tensor(
        x, dtype=torch.float32
    )


def calibrate(model, records):

    rng = np.random.default_rng(SEED + 2000)

    all_features = []
    all_experts = []
    all_targets = []

    for lat, lon, values, time in records:

        geo = coordinates(
            lat, lon, time, "geographic"
        )

        x = coordinates(
            lat, lon, time, "solar"
        )

        stations = station_context(lat, lon)

        for mode in MODES:

            context, query = observation_split(
                geo, mode, rng, stations,
                training=True
            )

            experts, features, mu, sigma = (
                expert_predictions(
                    model, x, values,
                    context, query
                )
            )

            # Balance the number of queries
            # contributed by each episode.
            keep = rng.choice(
                len(query),
                min(1024, len(query)),
                replace=False
            )

            all_features.append(features[keep])

            all_experts.append(
                (experts[keep] - mu) / sigma
            )

            all_targets.append(
                (values[query][keep] - mu)
                / sigma
            )

    X = np.concatenate(all_features)
    E = np.concatenate(all_experts)
    Y = np.concatenate(all_targets)

    center = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0), 1e-6)

    X = tensor((X - center) / scale)
    E = tensor(E)
    Y = tensor(Y)

    torch.manual_seed(SEED)

    gate = FusionGate()

    optimizer = torch.optim.AdamW(
        gate.parameters(),
        lr=0.002,
        weight_decay=0.001
    )

    for step in range(500):

        idx = torch.randint(
            0, len(X), (512,)
        )

        optimizer.zero_grad()

        weights = gate(X[idx])

        prediction = (
            weights * E[idx]
        ).sum(dim=-1)

        loss = (
            (prediction - Y[idx])**2
        ).mean()

        loss.backward()
        optimizer.step()

        if (step + 1) % 100 == 0:

            print(
                f"Gate step {step+1} | "
                f"loss={loss.item():.5f}",
                flush=True
            )

    gate.eval()

    return gate, center, scale


# ----------------------------------------
# 5. TRAIN GRAPH + CALIBRATE GATE
# ----------------------------------------

records = list(maps("train"))

assert len(records) == 40
assert len(set(r[3][:10] for r in records)) == 10

episodes = training_episodes("solar", SEED)

print("\nTraining solar graph expert")
print("Graph training maps: 32")
print("Gate calibration maps: 8")

graph_model = train_model(
    "graph",
    episodes[:32],
    600,
    SEED
)

del episodes

graph_model.eval()

for parameter in graph_model.parameters():
    parameter.requires_grad_(False)

gate, center, scale = calibrate(
    graph_model,
    records[32:]
)

torch.save({
    "graph": graph_model.state_dict(),
    "gate": gate.state_dict(),
    "feature_center": tensor(center),
    "feature_scale": tensor(scale)
}, OUT / "model.pt")


# ----------------------------------------
# 6. DEVELOPMENT EVALUATION
# ----------------------------------------

rng = np.random.default_rng(SEED + 1000)
rows = []

for lat, lon, values, time in maps("test"):

    geo = coordinates(
        lat, lon, time, "geographic"
    )

    x = coordinates(
        lat, lon, time, "solar"
    )

    stations = station_context(lat, lon)

    condition = (
        "storm_period"
        if time[:10] in [
            "2024-05-10", "2024-05-11"
        ]
        else "reference_period"
    )

    for mode in MODES:

        context, query = observation_split(
            geo, mode, rng, stations
        )

        experts, features, _, _ = (
            expert_predictions(
                graph_model, x, values,
                context, query
            )
        )

        with torch.no_grad():

            weights = gate(
                tensor(
                    (features - center) / scale
                )
            ).numpy()

        adaptive = (
            weights * experts
        ).sum(axis=1)

        predictions = {
            "Kriging": experts[:, 0],
            "ContextField": experts[:, 1],
            "SolarGraph": experts[:, 2],
            "EqualFusion": experts.mean(axis=1),
            "GeometryAwareFusion": adaptive
        }

        print(f"\n{time} | {mode}")

        for name, pred in predictions.items():

            metrics = evaluate(
                values[query], pred
            )

            rows.append({
                "timestamp": time,
                "condition": condition,
                "split": mode,
                "model": name,
                **metrics
            })

            print(
                f"{name:18s} "
                f"RMSE={metrics['rmse']:.4f}"
            )

        print(
            "Mean weights "
            "(Kriging, Field, Graph):",
            np.round(weights.mean(axis=0), 3)
        )

        np.savez_compressed(
            OUT / (
                time.replace(":", "-")
                + "_" + mode + ".npz"
            ),
            query=query,
            context=context,
            truth=values[query],
            prediction=adaptive,
            experts=experts,
            weights=weights
        )

        with (OUT / "results.csv").open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

print("\nTotal evaluations:", len(rows))
print("Results saved:", OUT / "results.csv")

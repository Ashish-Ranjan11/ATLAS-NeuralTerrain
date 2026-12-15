import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    load_data,
    make_split,
    arc_distance,
    evaluate
)

torch.set_num_threads(2)

# ==========================================
# 1. GEOGRAPHICAL GRAPH CONSTRUCTION
# ==========================================

def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype)


def build_episode(x, y, q, center, scale,
                  mu, sigma, reference, k=8):

    tree = cKDTree(x)

    # Observed nodes and their neighbors.
    _, neighbors = tree.query(x, k=k+1)

    neighbors = np.stack([
        row[row != i][:k]
        for i, row in enumerate(neighbors)
    ])

    # Find observed neighbors for query points.
    chord, indices = tree.query(q, k=k)
    distance = arc_distance(chord)

    # Distance-based aggregation weights.
    weights = 1 / np.maximum(distance, 1e-6)**2
    weights /= weights.sum(axis=1, keepdims=True)

    # Features describing observation coverage.
    coverage = np.column_stack([
        np.log1p(distance[:, 0] / reference),
        np.log1p(distance.mean(axis=1) / reference)
    ])

    return {
        "x": tensor((x-center)/scale),
        "y": tensor((y-mu)/sigma).reshape(-1, 1),
        "q": tensor((q-center)/scale),
        "edges": tensor(neighbors, torch.long),
        "indices": tensor(indices, torch.long),
        "weights": tensor(weights),
        "coverage": tensor(coverage)
    }


# ==========================================
# 2. GRAPH NEURAL NETWORK
# ==========================================

class GraphLayer(nn.Module):

    def __init__(self, hidden):
        super().__init__()

        self.linear = nn.Linear(
            hidden * 2, hidden
        )

        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edges):

        # Aggregate neighboring node features.
        neighborhood = h[edges].mean(dim=1)

        # Combine self and neighborhood features.
        combined = torch.cat(
            [h, neighborhood], dim=-1
        )

        update = F.relu(self.linear(combined))

        return self.norm(h + update)


class GraphEncoder(nn.Module):

    def __init__(self, hidden=48):
        super().__init__()

        # XYZ coordinates + observed value.
        self.input = nn.Linear(4, hidden)

        self.layers = nn.ModuleList([
            GraphLayer(hidden),
            GraphLayer(hidden)
        ])

    def forward(self, x, y, edges):

        h = F.relu(
            self.input(torch.cat([x, y], dim=-1))
        )

        for layer in self.layers:
            h = layer(h, edges)

        return h


# ==========================================
# 3. CONTINUOUS NEURAL FIELD
# ==========================================

class NeuralField(nn.Module):

    def __init__(self, hidden=64):
        super().__init__()

        self.smooth = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

        self.sin1 = nn.Linear(3, hidden)
        self.sin2 = nn.Linear(hidden, hidden)
        self.sin_out = nn.Linear(hidden, 1)

        # Begin with a smooth prediction.
        nn.init.zeros_(self.sin_out.weight)
        nn.init.zeros_(self.sin_out.bias)

    def forward(self, q):

        smooth = self.smooth(q)

        detail = torch.sin(5 * self.sin1(q))
        detail = torch.sin(5 * self.sin2(detail))
        detail = self.sin_out(detail)

        return smooth + 0.1 * detail


# ==========================================
# 4. COVERAGE-ADAPTIVE GATE
# ==========================================

class CoverageGate(nn.Module):

    def __init__(self):
        super().__init__()

        self.bias = nn.Parameter(
            torch.tensor(2.0)
        )

        self.raw_weights = nn.Parameter(
            torch.zeros(2)
        )

    def forward(self, coverage):

        # Nonnegative coefficients ensure
        # greater distance cannot increase
        # trust in the graph branch.
        weights = F.softplus(self.raw_weights)

        logits = self.bias - (
            coverage * weights
        ).sum(dim=-1, keepdim=True)

        return torch.sigmoid(logits)


# ==========================================
# 5. COMPLETE ATLAS ARCHITECTURE
# ==========================================

class Atlas(nn.Module):

    def __init__(self, variant="adaptive"):
        super().__init__()

        self.variant = variant

        self.encoder = GraphEncoder()
        self.field = NeuralField()
        self.gate = CoverageGate()

        self.graph_decoder = nn.Sequential(
            nn.Linear(48 + 3 + 2 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # Start graph predictions from IDW.
        nn.init.zeros_(
            self.graph_decoder[-1].weight
        )
        nn.init.zeros_(
            self.graph_decoder[-1].bias
        )

    def forward(self, batch):

        x = batch["x"]
        y = batch["y"]
        q = batch["q"]
        edges = batch["edges"]
        indices = batch["indices"]

        weights = batch["weights"].unsqueeze(-1)
        coverage = batch["coverage"]

        # Learn observed-node embeddings.
        h = self.encoder(x, y, edges)

        # Aggregate embeddings at query locations.
        local = (
            h[indices] * weights
        ).sum(dim=1)

        # Classical IDW as a stable starting point.
        idw = (
            y[indices] * weights
        ).sum(dim=1)

        graph_input = torch.cat([
            local, q, coverage, idw
        ], dim=-1)

        # Learn a correction to IDW.
        graph_pred = idw + self.graph_decoder(
            graph_input
        )

        field_pred = self.field(q)

        if self.variant == "graph":
            alpha = torch.ones_like(graph_pred)

        elif self.variant == "field":
            alpha = torch.zeros_like(graph_pred)

        elif self.variant == "fixed":
            alpha = torch.full_like(graph_pred, 0.5)

        else:
            alpha = self.gate(coverage)

        prediction = (
            alpha * graph_pred
            + (1-alpha) * field_pred
        )

        return prediction, graph_pred, field_pred, alpha


# ==========================================
# 6. EPISODIC TRAINING DATA
# ==========================================

def create_training_episodes(
    x, y, stats, seed, count=16
):

    rng = np.random.default_rng(seed)

    n = len(x)
    n_query = int(n * 0.20)

    episodes = []

    for i in range(count):

        if i % 2 == 0:
            # Randomly missing observations.
            query = rng.choice(
                n, n_query, replace=False
            )

        else:
            # Simulate a geographical hole
            # inside the outer training data.
            center_index = rng.integers(n)

            distance = np.linalg.norm(
                x - x[center_index],
                axis=1
            )

            query = np.argsort(distance)[:n_query]

        context = np.setdiff1d(
            np.arange(n), query
        )

        # Keep CPU training manageable.
        if len(query) > 512:
            query = rng.choice(
                query, 512, replace=False
            )

        assert not np.intersect1d(
            context, query
        ).size

        batch = build_episode(
            x[context],
            y[context],
            x[query],
            *stats
        )

        mu, sigma = stats[2:4]

        target = tensor(
            (y[query]-mu)/sigma
        ).reshape(-1, 1)

        episodes.append((batch, target))

    return episodes


# ==========================================
# 7. MODEL TRAINING
# ==========================================

def train_model(variant, episodes, steps, seed):

    torch.manual_seed(seed)

    model = Atlas(variant)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3
    )

    model.train()

    for step in range(steps):

        batch, target = episodes[
            step % len(episodes)
        ]

        optimizer.zero_grad()

        pred, graph, field, alpha = model(batch)

        loss = F.mse_loss(pred, target)

        if variant in ["fixed", "adaptive"]:
            # Keep both branches useful.
            loss += 0.25 * F.mse_loss(
                graph, target
            )

            loss += 0.25 * F.mse_loss(
                field, target
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss: {variant}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        if (step+1) % 100 == 0:
            print(
                f"{variant:10s} | "
                f"step {step+1:4d} | "
                f"loss {loss.item():.5f} | "
                f"alpha {alpha.mean().item():.3f}",
                flush=True
            )

    model.eval()

    return model


# ==========================================
# 8. BENCHMARK EVALUATION
# ==========================================

def run(domain, steps, seed, variants):

    coords, field = load_data(domain)
    values = field.ravel()

    output = Path("out/hybrid")
    output.mkdir(parents=True, exist_ok=True)

    rows = []

    for mode in ["random", "region"]:

        train, test = make_split(
            field, mode, seed
        )

        assert not np.intersect1d(
            train, test
        ).size

        x, y = coords[train], values[train]
        q, truth = coords[test], values[test]

        # Normalization from training data only.
        center = x.mean(axis=0)
        scale = max(
            x.std(axis=0).max(), 1e-8
        )

        mu = y.mean()
        sigma = max(y.std(), 1e-8)

        # Typical observed neighborhood distance.
        distances, _ = cKDTree(x).query(x, k=9)

        reference = max(
            np.median(
                arc_distance(distances[:, -1])
            ), 1e-6
        )

        stats = (
            center, scale, mu, sigma, reference
        )

        episodes = create_training_episodes(
            x, y, stats, seed
        )

        # Test measurements never enter this batch.
        test_batch = build_episode(
            x, y, q, *stats
        )

        print(f"\n{'='*55}")
        print(f"{domain.upper()} | {mode.upper()}")
        print(
            f"Observed: {len(train)} | "
            f"Held out: {len(test)}"
        )

        for variant in variants:

            model = train_model(
                variant, episodes, steps, seed
            )

            with torch.no_grad():

                pred, _, _, alpha = model(
                    test_batch
                )

            pred = pred.numpy().ravel()
            pred = pred * sigma + mu

            alpha = alpha.numpy().ravel()

            metrics = evaluate(truth, pred)

            row = {
                "domain": domain,
                "split": mode,
                "model": variant,
                "seed": seed,
                **metrics,
                "graph_weight": float(alpha.mean())
            }

            rows.append(row)

            print(
                f"\n{variant}: "
                f"RMSE={metrics['rmse']:.4f}, "
                f"MAE={metrics['mae']:.4f}, "
                f"R2={metrics['r2']:.4f}, "
                f"Graph weight={alpha.mean():.3f}\n",
                flush=True
            )

            stem = (
                f"{domain}_{mode}_{variant}"
                f"_seed{seed}"
            )

            torch.save(
                {
                    "variant": variant,
                    "model": model.state_dict(),
                    "center": tensor(center),
                    "scale": float(scale),
                    "mu": float(mu),
                    "sigma": float(sigma),
                    "reference": float(reference)
                },
                output / f"{stem}.pt"
            )

            np.savez_compressed(
                output / f"{stem}.npz",
                prediction=pred,
                truth=truth,
                alpha=alpha,
                test_indices=test,
                train_indices=train,
                coordinates=q,
                field_shape=field.shape,
                coverage=test_batch[
                    "coverage"
                ].numpy()
            )

            # Save results after each experiment.
            path = output / (
                f"{domain}_seed{seed}.csv"
            )

            with path.open("w", newline="") as f:

                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0])
                )

                writer.writeheader()
                writer.writerows(rows)

    print(f"Results saved to {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--domain",
        choices=["vtec", "terrain", "all"],
        default="all"
    )

    parser.add_argument(
        "--steps", type=int, default=300
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--variant",
        choices=[
            "graph", "field",
            "fixed", "adaptive", "all"
        ],
        default="all"
    )

    args = parser.parse_args()

    domains = (
        ["vtec", "terrain"]
        if args.domain == "all"
        else [args.domain]
    )

    variants = (
        ["graph", "field", "fixed", "adaptive"]
        if args.variant == "all"
        else [args.variant]
    )

    for domain in domains:

        run(
            domain,
            args.steps,
            args.seed,
            variants
        )

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree

torch.set_num_threads(2)

def spherical_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat)
    ])

def arc_distance(chord):
    return 6371.0088 * 2 * np.arcsin(
        np.clip(chord / 2, 0, 1)
    )

def load_data(domain):
    with np.load(f"out/{domain}.npz") as data:
        lat, lon = data["lat"], data["lon"]

        if domain == "vtec":
            values = data["vtec"][0]
        else:
            # Downsample for our initial CPU experiment.
            values = data["elevation"][::8, ::8]
            lat, lon = lat[::8], lon[::8]

    lon_grid, lat_grid = np.meshgrid(lon, lat)

    coords = spherical_xyz(
        lat_grid.ravel(), lon_grid.ravel()
    )

    return coords, values

def make_split(values, mode, seed):
    valid = np.flatnonzero(
        np.isfinite(values.ravel())
    )
    n_test = int(len(valid) * 0.30)

    if mode == "random":
        rng = np.random.default_rng(seed)
        test = rng.choice(
            valid, n_test, replace=False
        )
    else:
        r, c = np.unravel_index(valid, values.shape)
        score = (
            ((r - (values.shape[0]-1)/2)
             / values.shape[0])**2
            +
            ((c - (values.shape[1]-1)/2)
             / values.shape[1])**2
        )
        test = valid[np.argsort(score)[:n_test]]

    train = np.setdiff1d(valid, test)
    return train, test

def spatial_baselines(x, y, q, k=8):
    tree = cKDTree(x)
    chord, indices = tree.query(q, k=k)
    distance = arc_distance(chord)

    # Inverse Distance Weighting
    weights = 1 / np.maximum(distance, 1e-6)**2
    idw = (
        weights * y[indices]
    ).sum(axis=1) / weights.sum(axis=1)

    # Local ordinary kriging:
    # exponential covariance and small nugget.
    points = x[indices]

    pairwise = arc_distance(
        np.linalg.norm(
            points[:, :, None] -
            points[:, None, :], axis=-1
        )
    )

    train_d, _ = tree.query(x, k=k+1)
    scale = max(
        3 * np.median(
            arc_distance(train_d[:, -1])
        ), 1e-3
    )

    A = np.ones((len(q), k+1, k+1))
    A[:, :k, :k] = np.exp(-pairwise / scale)
    A[:, :k, :k] += 1e-6 * np.eye(k)
    A[:, k, k] = 0

    b = np.ones((len(q), k+1))
    b[:, :k] = np.exp(-distance / scale)

    solution = np.linalg.solve(
        A, b[..., None]
    ).squeeze(-1)

    kriging = (
        solution[:, :k] * y[indices]
    ).sum(axis=1)

    return {
        "IDW": idw,
        "Local Kriging": kriging
    }

class SineLayer(nn.Module):
    def __init__(self, din, dout, first=False):
        super().__init__()
        self.linear = nn.Linear(din, dout)
        self.omega = 30.0

        bound = (
            1 / din if first
            else np.sqrt(6 / din) / self.omega
        )

        with torch.no_grad():
            self.linear.weight.uniform_(
                -bound, bound
            )

    def forward(self, x):
        return torch.sin(
            self.omega * self.linear(x)
        )

def build_model(name):
    if name == "SIREN":
        return nn.Sequential(
            SineLayer(3, 64, first=True),
            SineLayer(64, 64),
            SineLayer(64, 64),
            nn.Linear(64, 1)
        )

    return nn.Sequential(
        nn.Linear(3, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 1)
    )

def train_neural(name, x, y, q, epochs, seed):
    torch.manual_seed(seed)

    # Normalization using observations only.
    center = x.mean(axis=0)
    scale = max(x.std(axis=0).max(), 1e-8)

    mu = y.mean()
    sigma = max(y.std(), 1e-8)

    X = torch.tensor(
        (x-center)/scale, dtype=torch.float32
    )
    Y = torch.tensor(
        (y-mu)/sigma, dtype=torch.float32
    ).reshape(-1, 1)

    Q = torch.tensor(
        (q-center)/scale, dtype=torch.float32
    )

    model = build_model(name)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4 if name == "SIREN" else 1e-3
    )
    loss_fn = nn.MSELoss()

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 100 == 0:
            print(
                f"{name} | epoch {epoch+1} | "
                f"loss {loss.item():.6f}"
            )

    model.eval()

    with torch.no_grad():
        pred = model(Q).numpy().ravel()

    return pred * sigma + mu

def evaluate(y, pred):
    err = pred-y
    denom = np.sum((y-y.mean())**2)

    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1-np.sum(err**2)/denom)
        if denom > 0 else float("nan")
    }

def run(domain, epochs, seed):
    coords, field = load_data(domain)
    values = field.ravel()
    rows = []

    for mode in ["random", "region"]:
        train, test = make_split(field, mode, seed)

        x, y = coords[train], values[train]
        q, truth = coords[test], values[test]

        print(f"\n{domain.upper()} | {mode}")
        print(
            f"Observed: {len(train)} | "
            f"Held out: {len(test)}"
        )

        predictions = spatial_baselines(x, y, q)

        for model in ["MLP", "SIREN"]:
            predictions[model] = train_neural(
                model, x, y, q, epochs, seed
            )

        for model, pred in predictions.items():
            result = evaluate(truth, pred)

            row = {
                "domain": domain,
                "split": mode,
                "model": model,
                "seed": seed,
                **result
            }

            rows.append(row)
            print(model, result)

    path = Path(
        f"out/benchmarks/{domain}_seed{seed}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved: {path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domain",
        choices=["vtec", "terrain", "all"],
        default="all"
    )
    parser.add_argument(
        "--epochs", type=int, default=300
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )
    args = parser.parse_args()

    domains = (
        ["vtec", "terrain"]
        if args.domain == "all"
        else [args.domain]
    )

    for domain in domains:
        run(domain, args.epochs, args.seed)

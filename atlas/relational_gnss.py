import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from atlas.spatial_baselines import (
    spherical_xyz,
    spatial_baselines,
    evaluate
)

from atlas.temporal_generalization import prepare
from atlas.gnss_domain_adaptation import make_split
from atlas.graph_neural_field import Atlas

DATA = Path("out/gnss/real_los")
OUT = Path("out/gnss/relational")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def read_epoch(path):

    df = pd.read_csv(
        path,
        dtype={
            "gps_site": str,
            "sat_id": str,
            "gnss_type": str
        },
        keep_default_na=False
    )

    numeric = [
        "tec", "gdlat", "glon", "ut1_unix"
    ]

    for name in numeric:
        df[name] = pd.to_numeric(
            df[name], errors="coerce"
        )

    df["gps_site"] = (
        df["gps_site"].str.strip().str.upper()
    )

    valid = np.isfinite(
        df[numeric].to_numpy(dtype=float)
    ).all(axis=1)

    valid &= df["gps_site"].ne("").to_numpy()
    valid &= df["tec"].between(0, 300).to_numpy()
    valid &= df["gdlat"].between(-90, 90).to_numpy()

    df = df[valid].reset_index(drop=True)

    assert df["ut1_unix"].nunique() == 1

    hour = (
        df["ut1_unix"].iloc[0] % 86400
    ) / 3600

    x = spherical_xyz(
        df["gdlat"].to_numpy(),
        df["glon"].to_numpy() + 15 * hour
    )

    y = df["tec"].to_numpy(dtype=float)
    sites = df["gps_site"].to_numpy()

    sats = (
        df["gnss_type"].str.strip().str.upper()
        + ":" + df["sat_id"].str.strip()
    ).to_numpy()

    def column(name):
        return pd.to_numeric(
            df[name], errors="coerce"
        ).to_numpy(dtype=float)

    elevation = np.nan_to_num(
        column("elm"), nan=0
    ).clip(0, 90) / 90

    azimuth = np.radians(
        np.nan_to_num(column("azm"), nan=0)
    )

    uncertainty = column("dlos_tec")

    known = (
        np.isfinite(uncertainty)
        & (uncertainty >= 0)
    )

    uncertainty = np.where(
        known, uncertainty, 0
    ).clip(0, 100)

    uncertainty = (
        np.log1p(uncertainty) / np.log(101)
    )

    receiver = spherical_xyz(
        column("gdlatr"),
        column("gdlonr") + 15 * hour
    )

    receiver = np.nan_to_num(receiver)

    features = np.column_stack([
        elevation,
        np.sin(azimuth),
        np.cos(azimuth),
        uncertainty,
        known.astype(float),
        receiver
    ])

    return x, y, sites, sats, features


def build(data, c, q):

    x, y, sites, sats, features = data

    batch, mu, sigma = prepare(
        x, y, c, q
    )

    baselines = spatial_baselines(
        x[c], y[c], x[q]
    )

    batch["meta"] = tensor(features[c])

    receiver_ids, _ = pd.factorize(sites[c])
    satellite_ids, _ = pd.factorize(sats[c])

    batch["receiver_ids"] = torch.tensor(
        receiver_ids, dtype=torch.long
    )

    batch["satellite_ids"] = torch.tensor(
        satellite_ids, dtype=torch.long
    )

    batch["anchor"] = tensor(
        (baselines["Local Kriging"] - mu) / sigma
    ).reshape(-1, 1)

    target = tensor(
        (y[q] - mu) / sigma
    ).reshape(-1, 1)

    return batch, target, mu, sigma, baselines


def group_mean(h, ids):

    groups = int(ids.max().item()) + 1

    sums = h.new_zeros((groups, h.shape[1]))
    counts = h.new_zeros((groups, 1))

    sums.index_add_(0, ids, h)

    counts.index_add_(
        0, ids, h.new_ones((len(h), 1))
    )

    means = sums / counts.clamp_min(1)

    return means[ids]


class RelationLayer(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.spatial = nn.Linear(
            hidden * 2, hidden
        )

        self.relations = nn.Linear(
            hidden * 3, hidden
        )

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, h, batch, use_relations):

        spatial = h[
            batch["edges"]
        ].mean(dim=1)

        h = self.norm1(
            h + F.relu(
                self.spatial(
                    torch.cat([h, spatial], dim=1)
                )
            )
        )

        if use_relations:

            receiver = group_mean(
                h, batch["receiver_ids"]
            )

            satellite = group_mean(
                h, batch["satellite_ids"]
            )

        else:

            receiver = torch.zeros_like(h)
            satellite = torch.zeros_like(h)

        combined = torch.cat([
            h, receiver, satellite
        ], dim=1)

        return self.norm2(
            h + F.relu(
                self.relations(combined)
            )
        )


class ResidualGNSSNetwork(nn.Module):

    def __init__(self, use_relations=True):

        super().__init__()

        self.use_relations = use_relations

        # 3 coordinates + VTEC + 8 metadata features
        self.encoder = nn.Linear(12, 48)

        self.layers = nn.ModuleList([
            RelationLayer(48),
            RelationLayer(48)
        ])

        self.decoder = nn.Sequential(
            nn.Linear(48 + 3 + 2 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, batch):

        h = F.relu(
            self.encoder(
                torch.cat([
                    batch["x"],
                    batch["y"],
                    batch["meta"]
                ], dim=1)
            )
        )

        for layer in self.layers:

            h = layer(
                h, batch, self.use_relations
            )

        weights = batch["weights"].unsqueeze(-1)

        local = (
            h[batch["indices"]] * weights
        ).sum(dim=1)

        features = torch.cat([
            local,
            batch["q"],
            batch["coverage"],
            batch["anchor"]
        ], dim=1)

        residual = self.decoder(features)

        return batch["anchor"] + residual


def create_episodes(files, seed):

    rng = np.random.default_rng(seed + 100)
    episodes = []

    for path in files:

        data = read_epoch(path)

        for repeat in range(2):

            for mode in ["random", "receiver"]:

                c, q = make_split(
                    data[2], mode, rng,
                    nc=3500, nq=512
                )

                batch, target, _, _, _ = build(
                    data, c, q
                )

                episodes.append((batch, target))

        print(
            "Prepared:", path.stem,
            "| Observations:", len(data[1]),
            flush=True
        )

    return episodes


def train(episodes, steps, seed, relations):

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    name = (
        "RelationalResidualGNN"
        if relations
        else "SpatialResidualGNN"
    )

    model = ResidualGNSSNetwork(relations)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005
    )

    model.train()

    for step in range(steps):

        batch, target = episodes[
            int(rng.integers(len(episodes)))
        ]

        optimizer.zero_grad()

        pred = model(batch)

        loss = F.mse_loss(pred, target)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        if (step + 1) % 50 == 0:

            print(
                f"{name} | "
                f"Step {step+1}/{steps} | "
                f"Loss={loss.item():.6f}",
                flush=True
            )

    torch.save(
        model.state_dict(),
        OUT / f"{name}_seed{seed}.pt"
    )

    return model.eval()


def run(seed, steps):

    train_files = sorted(
        DATA.glob("observations_2024-05-10T*.csv")
    )

    test_files = sorted(
        DATA.glob("observations_2024-05-11T*.csv")
    )

    assert len(train_files) == 12
    assert len(test_files) == 12

    episodes = create_episodes(
        train_files, seed
    )

    print("Training episodes:", len(episodes))

    spatial = train(
        episodes, steps, seed, False
    )

    relational = train(
        episodes, steps, seed, True
    )

    direct = Atlas("graph")

    direct.load_state_dict(
        torch.load(
            "out/gnss/direct_training/"
            f"GNSS_Direct_seed{seed}.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    direct.eval()

    rows = []

    for path in test_files:

        data = read_epoch(path)
        x, y, sites, _, _ = data

        rng = np.random.default_rng(seed)

        for mode in ["random", "receiver"]:

            c, q = make_split(
                sites, mode, rng,
                nc=3500, nq=3000
            )

            batch, _, mu, sigma, pred = build(
                data, c, q
            )

            with torch.no_grad():

                pred["GNSS_Direct"] = (
                    direct(batch)[0]
                    .numpy().ravel() * sigma + mu
                )

                pred["SpatialResidualGNN"] = (
                    spatial(batch)
                    .numpy().ravel() * sigma + mu
                )

                pred["RelationalResidualGNN"] = (
                    relational(batch)
                    .numpy().ravel() * sigma + mu
                )

            print("\n", path.stem, mode)

            for name, prediction in pred.items():

                metrics = evaluate(y[q], prediction)

                rows.append({
                    "epoch": path.stem,
                    "split": mode,
                    "model": name,
                    "seed": seed,
                    "steps": steps,
                    "context": len(c),
                    "queries": len(q),
                    **metrics
                })

                print(
                    f"{name:24s} | "
                    f"RMSE={metrics['rmse']:.5f} | "
                    f"MAE={metrics['mae']:.5f} | "
                    f"R2={metrics['r2']:.5f}"
                )

            pd.DataFrame(rows).to_csv(
                OUT / f"results_seed{seed}.csv",
                index=False
            )

    results = pd.DataFrame(rows)

    summary = (
        results.groupby(["split", "model"])
        [["mae", "rmse", "r2"]]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        OUT / f"summary_seed{seed}.csv",
        index=False
    )

    print("\nATLAS V3 FINAL RESULTS")
    print(summary.to_string(index=False))
    print("\nTotal evaluations:", len(results))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--steps", type=int, default=400
    )

    args = parser.parse_args()
    run(args.seed, args.steps)

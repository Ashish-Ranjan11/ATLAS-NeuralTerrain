import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from atlas.spatial_baselines import (
    spherical_xyz,
    spatial_baselines,
    evaluate,
    arc_distance
)

from atlas.temporal_generalization import prepare
from atlas.graph_neural_field import Atlas

DATA = Path("out/gnss/real_los")
OUT = Path("out/gnss/direct_training")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


def read_epoch(path):

    df = pd.read_csv(
        path,
        dtype={"gps_site": str},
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

    return x, y, sites


def make_split(sites, mode, rng, nc, nq):

    n = len(sites)

    if mode == "random":

        order = rng.permutation(n)

        count = int(n * 0.30)

        query = order[:count]
        context = order[count:]

    elif mode == "receiver":

        unique = pd.unique(sites)

        held = rng.choice(
            unique,
            max(1, int(len(unique) * 0.30)),
            replace=False
        )

        mask = np.isin(sites, held)

        context = np.flatnonzero(~mask)
        query = np.flatnonzero(mask)

    else:
        raise ValueError(mode)

    context = rng.choice(
        context,
        min(nc, len(context)),
        replace=False
    )

    query = rng.choice(
        query,
        min(nq, len(query)),
        replace=False
    )

    assert len(context) >= 10
    assert len(query) > 0
    assert not np.intersect1d(context, query).size

    if mode == "receiver":

        assert not np.intersect1d(
            sites[context],
            sites[query]
        ).size

    return context, query


def create_episodes(files, seed):

    rng = np.random.default_rng(seed + 100)
    episodes = []

    for path in files:

        x, y, sites = read_epoch(path)

        for repeat in range(2):

            for mode in ["random", "receiver"]:

                c, q = make_split(
                    sites, mode, rng,
                    nc=3500, nq=512
                )

                batch, mu, sigma = prepare(
                    x, y, c, q
                )

                target = torch.tensor(
                    (y[q] - mu) / sigma,
                    dtype=torch.float32
                ).reshape(-1, 1)

                episodes.append((batch, target))

        print(
            "Prepared training epoch:",
            path.stem,
            "| observations:", len(y),
            flush=True
        )

    print("Training episodes:", len(episodes))

    return episodes


def load_pretrained():

    model = Atlas("graph")

    model.load_state_dict(
        torch.load(
            "out/crossdate/solar_graph.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    return model.eval()


def train_graph(episodes, steps, seed, pretrained):

    torch.manual_seed(seed)

    model = (
        load_pretrained()
        if pretrained
        else Atlas("graph")
    )

    name = (
        "GNSS_Finetuned"
        if pretrained
        else "GNSS_Direct"
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )

    rng = np.random.default_rng(seed)

    for step in range(steps):

        index = int(rng.integers(len(episodes)))

        batch, target = episodes[index]

        optimizer.zero_grad()

        pred, _, _, _ = model(batch)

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
                f"Loss {loss.item():.6f}",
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

    assert len(train_files) == 12, (
        f"Expected 12 training epochs, "
        f"found {len(train_files)}"
    )

    assert len(test_files) == 12, (
        f"Expected 12 evaluation epochs, "
        f"found {len(test_files)}"
    )

    print("ATLAS DIRECT GNSS TRAINING")
    print("Training snapshots:", len(train_files))
    print("Evaluation snapshots:", len(test_files))

    episodes = create_episodes(
        train_files, seed
    )

    models = {
        "JPL_Frozen": load_pretrained(),
        "GNSS_Direct": train_graph(
            episodes, steps, seed, False
        ),
        "GNSS_Finetuned": train_graph(
            episodes, steps, seed, True
        )
    }

    results = []

    for path in test_files:

        x, y, sites = read_epoch(path)

        # Match the previous benchmark seed.
        rng = np.random.default_rng(seed)

        for mode in ["random", "receiver"]:

            c, q = make_split(
                sites, mode, rng,
                nc=3500, nq=3000
            )

            batch, mu, sigma = prepare(
                x, y, c, q
            )

            predictions = spatial_baselines(
                x[c], y[c], x[q]
            )

            distances, _ = cKDTree(x[c]).query(x[q])

            median_distance = float(
                np.median(arc_distance(distances))
            )

            for name, model in models.items():

                with torch.no_grad():

                    pred, _, _, _ = model(batch)

                predictions[name] = (
                    pred.cpu().numpy().ravel()
                    * sigma + mu
                )

            print("\n", path.stem, mode)

            for name, pred in predictions.items():

                metrics = evaluate(y[q], pred)

                results.append({
                    "epoch": path.stem,
                    "split": mode,
                    "model": name,
                    "seed": seed,
                    "steps": steps,
                    "context": len(c),
                    "queries": len(q),
                    "median_distance_km": median_distance,
                    **metrics
                })

                print(
                    f"{name:20s} | "
                    f"RMSE={metrics['rmse']:.4f} | "
                    f"MAE={metrics['mae']:.4f} | "
                    f"R2={metrics['r2']:.4f}"
                )

            pd.DataFrame(results).to_csv(
                OUT / f"results_seed{seed}.csv",
                index=False
            )

    results = pd.DataFrame(results)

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

    print("\nFINAL MEAN RESULTS")

    print(summary.to_string(index=False))

    print("\nTotal evaluations:", len(results))

    print("Saved:", OUT)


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

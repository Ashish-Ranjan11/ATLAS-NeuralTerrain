import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spherical_xyz,
    spatial_baselines,
    train_neural,
    evaluate,
    arc_distance
)

from atlas.graph_neural_field import Atlas
from atlas.temporal_generalization import prepare

OUT = Path("out/gnss")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


def load_models():

    models = {}

    for variant in ["graph", "fixed", "adaptive"]:

        path = Path(
            f"out/crossdate/solar_{variant}.pt"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint: {path}"
            )

        model = Atlas(variant)

        model.load_state_dict(
            torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()
        models[variant] = model

        print("Loaded:", path, flush=True)

    return models


def run(path, seed, max_context, max_queries):

    df = pd.read_csv(
        path,
        dtype={"gps_site": str, "gnss_type": str},
        keep_default_na=False
    )

    required = [
        "tec", "gdlat", "glon",
        "gps_site", "ut1_unix"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    numeric = [
        "tec", "gdlat", "glon", "ut1_unix"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=numeric).copy()

    df["gps_site"] = (
        df["gps_site"].str.strip().str.upper()
    )

    valid = np.isfinite(df[numeric]).all(axis=1)

    valid &= df["gps_site"].ne("")
    valid &= df["gdlat"].between(-90, 90)
    valid &= df["tec"].between(0, 300)

    df = df[valid].reset_index(drop=True)

    if df["ut1_unix"].nunique() != 1:
        raise ValueError(
            "Expected exactly one observation epoch"
        )

    rng = np.random.default_rng(seed)

    values = df["tec"].to_numpy()

    hours = (
        df["ut1_unix"].to_numpy() % 86400
    ) / 3600

    coords = spherical_xyz(
        df["gdlat"].to_numpy(),
        df["glon"].to_numpy() + 15 * hours
    )

    print("\nATLAS REAL GNSS BENCHMARK")
    print("=" * 65)
    print("Observations:", len(df))
    print("Receivers:", df["gps_site"].nunique())
    print("Mean VTEC:", values.mean())
    print("Maximum VTEC:", values.max())

    models = load_models()
    results = []

    for split in ["random", "receiver"]:

        if split == "random":

            order = rng.permutation(len(df))
            count = int(len(df) * 0.30)

            test = order[:count]
            train = order[count:]

        else:

            sites = df["gps_site"].unique()

            if len(sites) < 10:
                raise ValueError("Too few receivers")

            held_sites = rng.choice(
                sites,
                max(1, int(len(sites) * 0.30)),
                replace=False
            )

            mask = df["gps_site"].isin(
                held_sites
            ).to_numpy()

            train = np.flatnonzero(~mask)
            test = np.flatnonzero(mask)

        train = rng.choice(
            train,
            min(max_context, len(train)),
            replace=False
        )

        test = rng.choice(
            test,
            min(max_queries, len(test)),
            replace=False
        )

        assert not np.intersect1d(train, test).size

        if split == "receiver":

            assert not set(
                df.iloc[train]["gps_site"]
            ).intersection(
                df.iloc[test]["gps_site"]
            )

        if len(train) < 10 or len(test) == 0:
            raise ValueError("Insufficient observations")

        x = coords[train]
        y = values[train]
        q = coords[test]
        truth = values[test]

        distance, _ = cKDTree(x).query(q)

        median_distance = float(
            np.median(arc_distance(distance))
        )

        print("\n" + "=" * 65)
        print("HOLDOUT:", split.upper())
        print("Context observations:", len(train))
        print("Query observations:", len(test))
        print(
            "Median nearest distance:",
            round(median_distance, 2), "km"
        )

        predictions = spatial_baselines(x, y, q)

        predictions["MLP_per_map"] = train_neural(
            "MLP", x, y, q, 300, seed
        )

        batch, mu, sigma = prepare(
            coords, values, train, test
        )

        for name, model in models.items():

            with torch.no_grad():

                pred, _, _, alpha = model(batch)

            predictions[f"Solar_{name}"] = (
                pred.cpu().numpy().ravel()
                * sigma + mu
            )

            print(
                name,
                "Mean graph weight:",
                round(alpha.mean().item(), 4)
            )

        saved = pd.DataFrame({
            "latitude": df.iloc[test]["gdlat"].to_numpy(),
            "longitude": df.iloc[test]["glon"].to_numpy(),
            "receiver": df.iloc[test]["gps_site"].to_numpy(),
            "truth": truth
        })

        for name, pred in predictions.items():

            metrics = evaluate(truth, pred)

            results.append({
                "split": split,
                "model": name,
                "seed": seed,
                "context": len(train),
                "queries": len(test),
                "median_distance_km": median_distance,
                **metrics
            })

            saved[name] = pred

            print(
                f"{name:22s} | "
                f"RMSE={metrics['rmse']:.4f} | "
                f"MAE={metrics['mae']:.4f} | "
                f"R2={metrics['r2']:.4f}"
            )

        prefix = (
            f"{path.stem}_seed{seed}"
            f"_c{max_context}_q{max_queries}"
        )

        saved.to_csv(
            OUT / f"{prefix}_{split}_predictions.csv",
            index=False
        )

        pd.DataFrame(results).to_csv(
            OUT / f"{prefix}_metrics.csv",
            index=False
        )

    print("\nBENCHMARK COMPLETE")
    print("Total evaluations:", len(results))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file", type=Path, required=True
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--max-context", type=int, default=3500
    )

    parser.add_argument(
        "--max-queries", type=int, default=3000
    )

    args = parser.parse_args()

    run(
        args.file,
        args.seed,
        args.max_context,
        args.max_queries
    )

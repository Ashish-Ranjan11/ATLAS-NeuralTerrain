import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spherical_xyz,
    arc_distance,
    spatial_baselines,
    train_neural,
    evaluate
)

from atlas.graph_neural_field import (
    build_episode,
    train_model,
    tensor
)

DATA = Path("out/multiday")


# ==========================================
# 1. OBSERVATION GEOMETRY
# ==========================================

def coordinates(lat, lon, timestamp, frame):

    longitude, latitude = np.meshgrid(lon, lat)

    hour = int(str(timestamp)[11:13])

    if frame == "solar":
        longitude = longitude + 15 * hour

    return spherical_xyz(
        latitude.ravel(),
        longitude.ravel()
    )


def station_context(lat, lon):

    with open("out/stations.csv") as f:
        stations = list(csv.DictReader(f))

    station_xyz = spherical_xyz(
        np.array([
            float(s["latitude_deg"])
            for s in stations
        ]),
        np.array([
            float(s["longitude_deg"])
            for s in stations
        ])
    )

    grid_xyz = coordinates(
        lat, lon,
        "2024-01-01T00:00:00",
        "geographic"
    )

    _, indices = cKDTree(grid_xyz).query(
        station_xyz
    )

    return np.unique(indices)


# ==========================================
# 2. VALIDATION MASKS
# ==========================================

def observation_split(
    geo, mode, rng, stations,
    training=False
):

    n = len(geo)
    all_indices = np.arange(n)

    if mode == "stations":

        context = stations.copy()

        # Simulate station dropout during training.
        if training:
            count = max(
                9, int(len(context) * 0.8)
            )

            context = rng.choice(
                context, count,
                replace=False
            )

        query = np.setdiff1d(
            all_indices, context
        )

    elif mode == "random":

        query = rng.choice(
            n, int(n * 0.30),
            replace=False
        )

        context = np.setdiff1d(
            all_indices, query
        )

    else:

        if training:
            center = geo[rng.integers(n)]
        else:
            # Fixed Pacific-centered gap.
            center = spherical_xyz(
                np.array([-20.0]),
                np.array([-140.0])
            )[0]

        distance = np.linalg.norm(
            geo - center, axis=1
        )

        query = np.argsort(
            distance
        )[:int(n * 0.30)]

        context = np.setdiff1d(
            all_indices, query
        )

    assert len(context) > 8
    assert not np.intersect1d(
        context, query
    ).size

    return context, query


# ==========================================
# 3. CONTEXT-ONLY NORMALIZATION
# ==========================================

def prepare(x, values, context, query):

    xc = x[context]
    yc = values[context]

    mu = float(yc.mean())
    sigma = max(float(yc.std()), 1e-8)

    d, _ = cKDTree(xc).query(
        xc, k=9
    )

    reference = max(
        np.median(
            arc_distance(d[:, -1])
        ), 1e-6
    )

    batch = build_episode(
        xc,
        yc,
        x[query],
        np.zeros(3),
        1.0,
        mu,
        sigma,
        reference
    )

    return batch, mu, sigma


# ==========================================
# 4. LOAD HISTORICAL MAPS
# ==========================================

def maps(partition):

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    for record in manifest:

        if record["partition"] != partition:
            continue

        path = DATA / (
            record["date"] + ".npz"
        )

        with np.load(path) as d:

            lat = d["lat"]
            lon = d["lon"]

            for values, timestamp in zip(
                d["vtec"], d["time_utc"]
            ):

                yield (
                    lat,
                    lon,
                    values.ravel(),
                    str(timestamp)
                )


# ==========================================
# 5. MULTI-DAY EPISODIC LEARNING
# ==========================================

def training_episodes(frame, seed):

    rng = np.random.default_rng(seed)
    episodes = []

    modes = [
        "random", "region", "stations"
    ]

    for i, (lat, lon, values, time) in enumerate(
        maps("train")
    ):

        geo = coordinates(
            lat, lon, time, "geographic"
        )

        x = coordinates(
            lat, lon, time, frame
        )

        stations = station_context(lat, lon)

        context, query = observation_split(
            geo,
            modes[i % len(modes)],
            rng,
            stations,
            training=True
        )

        if len(query) > 512:
            query = rng.choice(
                query, 512,
                replace=False
            )

        batch, mu, sigma = prepare(
            x, values, context, query
        )

        target = tensor(
            (values[query]-mu)/sigma
        ).reshape(-1, 1)

        episodes.append((batch, target))

    print(
        f"{frame}: {len(episodes)} "
        "training episodes"
    )

    return episodes


# ==========================================
# 6. TRAIN AND FREEZE MODELS
# ==========================================

def train_all(steps, seed, output):

    models = {}

    for frame in ["geographic", "solar"]:

        episodes = training_episodes(
            frame, seed
        )

        for variant in [
            "graph", "field",
            "fixed", "adaptive"
        ]:

            name = f"{frame}_{variant}"

            print(f"\nTraining {name}")

            model = train_model(
                variant,
                episodes,
                steps,
                seed
            )

            model.eval()

            for parameter in model.parameters():
                parameter.requires_grad_(False)

            models[name] = model

            torch.save(
                model.state_dict(),
                output / f"{name}.pt"
            )

        del episodes

    return models


# ==========================================
# 7. UNSEEN DATE EVALUATION
# ==========================================

def run(steps, seed, mlp_epochs, output):

    output.mkdir(
        parents=True, exist_ok=True
    )

    models = train_all(
        steps, seed, output
    )

    rng = np.random.default_rng(seed + 1000)
    rows = []

    for lat, lon, values, time in maps("test"):

        geo = coordinates(
            lat, lon, time, "geographic"
        )

        stations = station_context(lat, lon)

        condition = (
            "storm_period"
            if time[:10] in [
                "2024-05-10", "2024-05-11"
            ]
            else "reference_period"
        )

        for mode in [
            "random", "region", "stations"
        ]:

            context, query = observation_split(
                geo, mode, rng, stations
            )

            truth = values[query]

            print(
                f"\n{time} | {mode} | "
                f"observed={len(context)} | "
                f"queries={len(query)}",
                flush=True
            )

            predictions = spatial_baselines(
                geo[context],
                values[context],
                geo[query]
            )

            predictions["MLP_per_map"] = train_neural(
                "MLP",
                geo[context],
                values[context],
                geo[query],
                mlp_epochs,
                seed
            )

            for frame in [
                "geographic", "solar"
            ]:

                x = coordinates(
                    lat, lon, time, frame
                )

                batch, mu, sigma = prepare(
                    x, values, context, query
                )

                for variant in [
                    "graph", "field",
                    "fixed", "adaptive"
                ]:

                    name = f"{frame}_{variant}"

                    model = models[name]

                    with torch.no_grad():

                        prediction, _, _, _ = (
                            model(batch)
                        )

                    predictions[name] = (
                        prediction.numpy().ravel()
                        * sigma + mu
                    )

            for name, pred in predictions.items():

                metrics = evaluate(truth, pred)

                rows.append({
                    "timestamp": time,
                    "condition": condition,
                    "split": mode,
                    "model": name,
                    "observed": len(context),
                    "queries": len(query),
                    "seed": seed,
                    **metrics
                })

                print(
                    f"{name:24s} "
                    f"RMSE={metrics['rmse']:.4f}"
                )

            with (
                output / "results.csv"
            ).open("w", newline="") as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0])
                )

                writer.writeheader()
                writer.writerows(rows)

    print("\nSaved:", output / "results.csv")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=600
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--mlp-epochs", type=int, default=300
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/crossdate")
    )

    args = parser.parse_args()

    run(
        args.steps,
        args.seed,
        args.mlp_epochs,
        args.output
    )

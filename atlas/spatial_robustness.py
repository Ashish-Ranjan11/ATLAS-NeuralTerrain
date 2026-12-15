import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    load_data,
    make_split,
    spatial_baselines,
    train_neural,
    arc_distance,
    evaluate
)

from atlas.graph_neural_field import (
    build_episode,
    create_training_episodes,
    train_model
)


def new_split(coords, field, mode, seed):

    if mode == "random":
        return make_split(field, mode, seed)

    valid = np.flatnonzero(
        np.isfinite(field.ravel())
    )

    rows, cols = field.shape

    locations = {
        "northwest": (0.25, 0.25),
        "southeast": (0.75, 0.75)
    }

    r, c = locations[mode]

    center_index = np.ravel_multi_index(
        (int(r * (rows-1)), int(c * (cols-1))),
        field.shape
    )

    center = coords[center_index]

    distance = np.linalg.norm(
        coords[valid] - center,
        axis=1
    )

    count = int(0.30 * len(valid))

    test = valid[np.argsort(distance)[:count]]
    train = np.setdiff1d(valid, test)

    return train, test


def run(domain, seed, steps, epochs):

    coords, field = load_data(domain)
    values = field.ravel()

    output = Path("out/robustness")
    output.mkdir(parents=True, exist_ok=True)

    results = []

    path = output / f"{domain}_seed{seed}.csv"

    for split in [
        "random", "northwest", "southeast"
    ]:

        train, test = new_split(
            coords, field, split, seed
        )

        assert np.intersect1d(
            train, test
        ).size == 0

        x, y = coords[train], values[train]
        q, truth = coords[test], values[test]

        print(f"\n{domain.upper()} | {split}")
        print(f"Train={len(train)} Test={len(test)}")

        predictions = spatial_baselines(x, y, q)

        for name in ["MLP", "SIREN"]:

            predictions[name] = train_neural(
                name, x, y, q, epochs, seed
            )

        center = x.mean(axis=0)
        scale = max(x.std(axis=0).max(), 1e-8)

        mu = y.mean()
        sigma = max(y.std(), 1e-8)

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

        batch = build_episode(
            x, y, q, *stats
        )

        for variant in [
            "graph", "field", "fixed", "adaptive"
        ]:

            model = train_model(
                variant, episodes, steps, seed
            )

            with torch.no_grad():

                pred, _, _, alpha = model(batch)

            predictions[variant] = (
                pred.numpy().ravel() * sigma + mu
            )

        for name, prediction in predictions.items():

            metrics = evaluate(truth, prediction)

            results.append({
                "domain": domain,
                "split": split,
                "model": name,
                "seed": seed,
                **metrics
            })

            print(
                f"{name:18s} "
                f"RMSE={metrics['rmse']:.4f} "
                f"MAE={metrics['mae']:.4f}"
            )

        with path.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0])
            )

            writer.writeheader()
            writer.writerows(results)

    print(f"\nSaved: {path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--domain",
        choices=["vtec", "terrain", "all"],
        default="all"
    )

    parser.add_argument(
        "--seed", type=int, default=123
    )

    parser.add_argument(
        "--steps", type=int, default=300
    )

    parser.add_argument(
        "--epochs", type=int, default=300
    )

    args = parser.parse_args()

    domains = (
        ["vtec", "terrain"]
        if args.domain == "all"
        else [args.domain]
    )

    for domain in domains:
        run(
            domain,
            args.seed,
            args.steps,
            args.epochs
        )

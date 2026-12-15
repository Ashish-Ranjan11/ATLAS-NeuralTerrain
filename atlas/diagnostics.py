import numpy as np
import torch

from atlas.spatial_baselines import load_data, evaluate
from atlas.graph_neural_field import Atlas, build_episode

for domain in ["vtec", "terrain"]:

    coords, field = load_data(domain)
    values = field.ravel()

    for split in ["random", "region"]:

        stem = f"out/hybrid/{domain}_{split}_adaptive_seed42"

        checkpoint = torch.load(
            stem + ".pt",
            map_location="cpu",
            weights_only=True
        )

        with np.load(stem + ".npz") as saved:
            train = saved["train_indices"]
            test = saved["test_indices"]

        model = Atlas("adaptive")
        model.load_state_dict(checkpoint["model"])
        model.eval()

        batch = build_episode(
            coords[train],
            values[train],
            coords[test],
            checkpoint["center"].numpy(),
            checkpoint["scale"],
            checkpoint["mu"],
            checkpoint["sigma"],
            checkpoint["reference"]
        )

        with torch.no_grad():
            pred, graph, neural, alpha = model(batch)

        mu = checkpoint["mu"]
        sigma = checkpoint["sigma"]

        def restore(x):
            return x.numpy().ravel() * sigma + mu

        truth = values[test]
        weights = alpha.numpy().ravel()

        print(f"\n{'=' * 60}")
        print(f"{domain.upper()} | {split.upper()}")
        print("=" * 60)

        print("Mean graph weight:", weights.mean())
        print("Minimum graph weight:", weights.min())
        print("Maximum graph weight:", weights.max())
        print("Gate standard deviation:", weights.std())

        variants = {
            "Learned gate": restore(pred),
            "Equal weighting": restore(
                0.5 * graph + 0.5 * neural
            ),
            "Graph branch": restore(graph),
            "Field branch": restore(neural)
        }

        for name, prediction in variants.items():

            result = evaluate(truth, prediction)

            print(
                f"{name:20s} "
                f"RMSE={result['rmse']:.4f}"
            )

        # Examine performance across coverage levels.
        distance = batch["coverage"][:, 1].numpy()

        groups = np.array_split(
            np.argsort(distance), 4
        )

        prediction = restore(pred)

        print("\nCoverage analysis:")

        for i, group in enumerate(groups):

            rmse = evaluate(
                truth[group],
                prediction[group]
            )["rmse"]

            print(
                f"Group {i+1} | "
                f"Graph weight={weights[group].mean():.3f} | "
                f"RMSE={rmse:.4f}"
            )

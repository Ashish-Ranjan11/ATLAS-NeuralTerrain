import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

from atlas.spatial_baselines import (
    spherical_xyz,
    arc_distance,
)

from atlas.relational_gnss import read_epoch

from atlas.coverage_aware_fusion import (
    statistical_experts,
)

ROOT = Path("out/gnss")
OUT = ROOT / "global_reconstruction"

CALIBRATION = (
    ROOT
    / "predictive_uncertainty"
    / "interval_calibration.csv"
)

DEVELOPMENT = (
    ROOT
    / "coverage_aware_fusion"
    / "predictions.csv"
)

RESOLUTION = 2.5
CHUNK_SIZE = 1024


def locate_snapshot(day, hour):

    name = (
        f"observations_{day}T"
        f"{hour:02d}-00-00.csv"
    )

    for folder in [
        ROOT / "real_los",
        ROOT / "independent_observations",
    ]:

        path = folder / name

        if path.is_file():
            return path

    raise FileNotFoundError(name)


def global_grid():

    lat = np.arange(
        -90 + RESOLUTION / 2,
        90,
        RESOLUTION,
    )

    lon = np.arange(
        -180 + RESOLUTION / 2,
        180,
        RESOLUTION,
    )

    longitude, latitude = np.meshgrid(
        lon, lat
    )

    return latitude, longitude


def geographic_coordinates(x, hour):

    latitude = np.degrees(
        np.arcsin(
            np.clip(x[:, 2], -1, 1)
        )
    )

    longitude = np.degrees(
        np.arctan2(
            x[:, 1], x[:, 0]
        )
    ) - 15 * hour

    longitude = (
        (longitude + 180) % 360 - 180
    )

    return latitude, longitude


def reconstruct(x, y, q, budget):

    kriging = []
    trend = []

    for start in range(
        0, len(q), CHUNK_SIZE
    ):

        block = q[
            start:start + CHUNK_SIZE
        ]

        kp, tp = statistical_experts(
            x, y, block, budget
        )

        kriging.append(kp)
        trend.append(tp)

    return (
        np.concatenate(kriging),
        np.concatenate(trend),
    )


def estimate_uncertainty(
    nearest, prediction, budget, level
):

    frame = pd.read_csv(CALIBRATION)

    subset = frame[
        (frame["model"] == "TrendResidual")
        & (frame["context"] == budget)
        & np.isclose(frame["level"], level)
        & (
            frame["method"]
            == "DistanceConditioned"
        )
    ]

    lookup = subset.set_index(
        "distance_band"
    )["half_width"].to_dict()

    bands = np.where(
        nearest < 100,
        "0-100",
        np.where(
            nearest < 500,
            "100-500",
            "500+",
        ),
    )

    half_width = np.array([
        lookup[band] for band in bands
    ])

    calibration_points = pd.read_csv(
        DEVELOPMENT,
        usecols=["context", "nearest_km"],
    )

    support_limit = float(
        calibration_points.loc[
            calibration_points["context"] == budget,
            "nearest_km",
        ].max()
    )

    outside = nearest > support_limit

    lower = prediction - half_width
    upper = prediction + half_width

    # Do not assign calibrated uncertainty
    # beyond observed calibration distances.

    lower[outside] = np.nan
    upper[outside] = np.nan

    return (
        lower,
        upper,
        outside,
        support_limit,
    )


def configure_axis(ax):

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)

    ax.set_xticks(
        np.arange(-180, 181, 60)
    )

    ax.set_yticks(
        np.arange(-90, 91, 30)
    )

    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")

    ax.grid(
        alpha=0.15,
        linewidth=0.5,
    )

    ax.set_aspect("equal")


def plot_results(
    latitude,
    longitude,
    observed_lat,
    observed_lon,
    observed_vtec,
    prediction,
    kriging,
    nearest,
    lower,
    upper,
    outside,
    title,
    destination,
    level,
):

    shape = latitude.shape

    fig, axes = plt.subplots(
        2, 3,
        figsize=(19, 9),
        constrained_layout=True,
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    vmin = min(
        float(observed_vtec.min()),
        float(prediction.min()),
    )

    vmax = max(
        float(observed_vtec.max()),
        float(prediction.max()),
    )

    observation_plot = axes[0, 0].scatter(
        observed_lon,
        observed_lat,
        c=observed_vtec,
        s=5,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    axes[0, 0].set_title(
        "Available GNSS observations"
    )

    fig.colorbar(
        observation_plot,
        ax=axes[0, 0],
        label="TECU",
    )

    def panel(
        ax, values, name, label,
        cmap="viridis",
        **kwargs,
    ):

        image = ax.pcolormesh(
            longitude,
            latitude,
            values.reshape(shape),
            shading="auto",
            cmap=cmap,
            **kwargs,
        )

        ax.set_title(name)

        fig.colorbar(
            image,
            ax=ax,
            label=label,
        )

    panel(
        axes[0, 1],
        prediction,
        "Trend-residual VTEC reconstruction",
        "TECU",
        vmin=vmin,
        vmax=vmax,
    )

    panel(
        axes[0, 2],
        upper - lower,
        f"{level * 100:.0f}% nominal interval width",
        "TECU",
        cmap="magma",
    )

    panel(
        axes[1, 0],
        nearest,
        "Nearest observation distance",
        "km",
        cmap="cividis",
    )

    panel(
        axes[1, 1],
        np.abs(prediction - kriging),
        "Statistical model disagreement",
        "TECU",
        cmap="inferno",
    )

    panel(
        axes[1, 2],
        outside.astype(float),
        "Outside calibration distance range",
        "1 = unsupported distance",
        cmap="Greys",
        vmin=0,
        vmax=1,
    )

    for ax in axes.ravel():
        configure_axis(ax)

    fig.savefig(
        destination / "global_reconstruction.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)


def run(args):

    source = locate_snapshot(
        args.date,
        args.hour,
    )

    x, y, sites, sats, features = read_epoch(
        source
    )

    if len(y) < args.context:

        raise ValueError(
            "Insufficient observations for context budget"
        )

    rng = np.random.default_rng(args.seed)

    indices = rng.permutation(
        len(y)
    )[:args.context]

    xc = x[indices]
    yc = y[indices]

    latitude, longitude = global_grid()

    q = spherical_xyz(
        latitude.ravel(),
        longitude.ravel() + 15 * args.hour,
    )

    print("Source:", source)
    print("Available observations:", len(y))
    print("Selected context:", len(yc))
    print("Prediction locations:", len(q))

    kriging, prediction = reconstruct(
        xc, yc, q, args.context
    )

    nearest, _ = cKDTree(xc).query(q)
    nearest = arc_distance(nearest)

    lower, upper, outside, support_limit = (
        estimate_uncertainty(
            nearest,
            prediction,
            args.context,
            args.level,
        )
    )

    assert np.isfinite(prediction).all()
    assert np.isfinite(kriging).all()

    destination = OUT / (
        f"{args.date}T{args.hour:02d}-00"
        f"_context{args.context}"
        f"_seed{args.seed}"
        f"_level{int(args.level * 100)}"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.DataFrame({
        "latitude": latitude.ravel(),
        "longitude": longitude.ravel(),
        "vtec": prediction,
        "calibrated_kriging": kriging,
        "nearest_observation_km": nearest,
        "lower_interval": lower,
        "upper_interval": upper,
        "interval_width": upper - lower,
        "outside_distance_support": outside,
        "negative_prediction": prediction < 0,
        "model_disagreement": np.abs(
            prediction - kriging
        ),
    })

    results.to_csv(
        destination / "global_field.csv",
        index=False,
    )

    obs_lat, obs_lon = geographic_coordinates(
        xc, args.hour
    )

    pd.DataFrame({
        "latitude": obs_lat,
        "longitude": obs_lon,
        "vtec": yc,
    }).to_csv(
        destination / "observations.csv",
        index=False,
    )

    metadata = {
        "date": args.date,
        "hour_utc": args.hour,
        "source": source.name,
        "context": args.context,
        "seed": args.seed,
        "resolution_degrees": RESOLUTION,
        "grid_points": len(q),
        "nominal_coverage": args.level,
        "calibration_distance_limit_km":
            support_limit,
        "outside_distance_support_pct":
            float(outside.mean() * 100),
        "negative_prediction_pct":
            float((prediction < 0).mean() * 100),
        "minimum_vtec": float(prediction.min()),
        "maximum_vtec": float(prediction.max()),
        "mean_grid_vtec": float(prediction.mean()),
    }

    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    plot_results(
        latitude,
        longitude,
        obs_lat,
        obs_lon,
        yc,
        prediction,
        kriging,
        nearest,
        lower,
        upper,
        outside,
        f"ATLAS | {args.date} "
        f"{args.hour:02d}:00 UTC | "
        f"{args.context} observations",
        destination,
        args.level,
    )

    print("\nGLOBAL RECONSTRUCTION SUMMARY")
    print(json.dumps(metadata, indent=2))
    print("\nSaved:", destination)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date", default="2024-05-11"
    )

    parser.add_argument(
        "--hour", type=int,
        choices=range(0, 24, 2),
        default=12,
    )

    parser.add_argument(
        "--context", type=int,
        choices=[500, 3500],
        default=3500,
    )

    parser.add_argument(
        "--seed", type=int,
        default=42,
    )

    parser.add_argument(
        "--level", type=float,
        choices=[0.90, 0.95],
        default=0.95,
    )

    run(parser.parse_args())

from pathlib import Path

import numpy as np
import pandas as pd

from atlas import multiscale_reconstruction as multi

from atlas.relational_gnss import read_epoch

from atlas.spatial_baselines import (
    spherical_xyz,
    arc_distance,
    evaluate,
)

OUT = Path("out/gnss/physics_aware_reconstruction")

DEVELOPMENT = Path("out/gnss/real_los")
INDEPENDENT = Path("out/gnss/independent_observations")

DATES = [
    ("2024-05-10", "calibration", DEVELOPMENT),
    ("2024-05-11", "development", DEVELOPMENT),
    ("2024-03-17", "reference", INDEPENDENT),
    ("2024-03-24", "storm_period", INDEPENDENT),
    ("2024-10-10", "storm_period", INDEPENDENT),
    ("2024-10-13", "reference", INDEPENDENT),
]

SEED = 42
RADIUS = 750
BUDGETS = (500, 3500)
EARTH_RADIUS = 6371.0088
HEIGHT = 350.0
SCALE = 1200.0
NUGGET = 0.1

REGIONS = {
    "Europe": (50, 10),
    "North_America": (40, -100),
    "East_Asia": (35, 120),
}

FAMILIES = [
    "TrendResidual",
    "ElevationWeighted",
    "ErrorWeighted",
]


def mapping_factor(elevation):

    angle = np.radians(elevation)

    return 1 / np.sqrt(
        1 - (
            EARTH_RADIUS
            * np.cos(angle)
            / (EARTH_RADIUS + HEIGHT)
        ) ** 2
    )


def load_observations(path):

    x, y, sites, sats, features = read_epoch(path)

    frame = pd.read_csv(
        path,
        dtype={"gps_site": str},
        keep_default_na=False,
    )

    required = [
        "tec", "gdlat", "glon",
        "ut1_unix", "elm",
        "dlos_tec",
    ]

    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{path.name}: missing metadata {missing}"
        )

    for column in required + ["los_tec"]:

        if column in frame.columns:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

    frame["gps_site"] = (
        frame["gps_site"]
        .str.strip()
        .str.upper()
    )

    valid = (
        np.isfinite(frame["tec"])
        & np.isfinite(frame["gdlat"])
        & np.isfinite(frame["glon"])
        & np.isfinite(frame["ut1_unix"])
        & frame["tec"].between(0, 300)
        & frame["gdlat"].between(-90, 90)
        & frame["gps_site"].ne("")
    )

    frame = frame.loc[valid].reset_index(drop=True)

    # Verify alignment against the existing loader.
    # Never attach metadata to unverified observations.

    assert len(frame) == len(y), (
        "Metadata and existing loader lengths differ"
    )

    hour = float(
        frame["ut1_unix"].iloc[0] % 86400
    ) / 3600

    coordinates = spherical_xyz(
        frame["gdlat"].to_numpy(),
        frame["glon"].to_numpy() + 15 * hour,
    )

    np.testing.assert_allclose(
        coordinates, x,
        atol=1e-6,
        rtol=1e-6,
    )

    np.testing.assert_allclose(
        frame["tec"].to_numpy(),
        y,
        atol=1e-5,
        rtol=1e-6,
    )

    np.testing.assert_array_equal(
        frame["gps_site"].to_numpy(),
        sites,
    )

    elevation = frame["elm"].to_numpy(dtype=float)

    valid_elevation = (
        np.isfinite(elevation)
        & (elevation >= 30)
        & (elevation <= 90)
    )

    # Missing geometry receives a neutral weight.
    safe_elevation = np.where(
        valid_elevation, elevation, 90.0
    )

    factor = mapping_factor(safe_elevation)

    slant_error = frame[
        "dlos_tec"
    ].to_numpy(dtype=float)

    valid_error = (
        np.isfinite(slant_error)
        & (slant_error > 0)
        & valid_elevation
    )

    vertical_error = np.where(
        valid_error,
        slant_error / factor,
        np.nan,
    )

    diagnostics = {
        "epoch": path.stem,
        "observations": len(y),
        "valid_elevation_fraction":
            float(valid_elevation.mean()),
        "valid_error_fraction":
            float(valid_error.mean()),
        "median_mapping_factor":
            float(np.median(factor)),
    }

    if "los_tec" in frame.columns:

        stec = frame[
            "los_tec"
        ].to_numpy(dtype=float)

        usable = (
            np.isfinite(stec)
            & valid_elevation
        )

        if usable.any():

            difference = (
                stec[usable] / factor[usable]
                - y[usable]
            )

            diagnostics["mapping_mae"] = float(
                np.mean(np.abs(difference))
            )

            diagnostics["mapping_rmse"] = float(
                np.sqrt(np.mean(difference ** 2))
            )

    return (
        x, y,
        safe_elevation,
        vertical_error,
        diagnostics,
    )


def error_multiplier(error):

    valid = np.isfinite(error) & (error > 0)

    if not valid.any():

        return np.ones(len(error))

    median = max(
        float(np.median(error[valid])),
        1e-6,
    )

    ratio = np.ones(len(error))

    ratio[valid] = np.clip(
        error[valid] / median,
        0.5, 2.0,
    ) ** 2

    return ratio


def weighted_kriging(
    distance, pairwise, nugget
):

    n, k = distance.shape

    matrix = np.ones(
        (n, k + 1, k + 1)
    )

    matrix[:, :k, :k] = np.exp(
        -pairwise / SCALE
    )

    index = np.arange(k)

    matrix[:, index, index] += nugget

    matrix[:, k, k] = 0

    rhs = np.ones((n, k + 1))

    rhs[:, :k] = np.exp(
        -distance / SCALE
    )

    solution = np.linalg.solve(
        matrix, rhs[..., None]
    ).squeeze(-1)

    return solution[:, :k]


def predict(x, y, q, elevation, error):

    context_trend, query_trend = (
        multi.fit_background(x, y, q)
    )

    residual = y - context_trend

    idx, distance, pairwise = (
        multi.neighborhood(x, q, k=16)
    )

    elevation_multiplier = (
        1 / np.sin(np.radians(elevation)) ** 2
    )

    uncertainty_multiplier = (
        error_multiplier(error)
    )

    nugget = {
        "TrendResidual": np.full(
            len(x), NUGGET
        ),
        "ElevationWeighted":
            NUGGET * elevation_multiplier,
        "ErrorWeighted":
            NUGGET * uncertainty_multiplier,
    }

    predictions = {}

    for name, penalty in nugget.items():

        weights = weighted_kriging(
            distance,
            pairwise,
            penalty[idx],
        )

        predictions[name] = (
            query_trend
            + (weights * residual[idx]).sum(axis=1)
        )

    predictions["NonnegativeTrend"] = np.maximum(
        predictions["TrendResidual"], 0
    )

    return predictions


def run_day(day, condition, folder, selected=None):

    rng = np.random.default_rng(SEED)

    files = sorted(
        folder.glob(f"observations_{day}T*.csv")
    )

    assert len(files) == 12, (
        f"{day}: expected 12 snapshots"
    )

    rows = []
    audit = []

    for path in files:

        x, y, elevation, error, diagnostics = (
            load_observations(path)
        )

        diagnostics["date"] = day

        audit.append(diagnostics)

        hour = int(
            path.stem.split("T")[-1].split("-")[0]
        )

        for region, (lat, lon) in REGIONS.items():

            center = spherical_xyz(
                np.array([lat]),
                np.array([lon + 15 * hour]),
            )[0]

            distance = arc_distance(
                np.linalg.norm(
                    x - center, axis=1
                )
            )

            inside = np.flatnonzero(
                distance <= RADIUS
            )

            outside = np.flatnonzero(
                distance > RADIUS
            )

            if len(inside) < 100:
                continue

            if len(outside) < max(BUDGETS):
                continue

            q = rng.choice(
                inside,
                min(1000, len(inside)),
                replace=False,
            )

            order = rng.permutation(outside)

            for budget in BUDGETS:

                c = order[:budget]

                assert not np.intersect1d(
                    c, q
                ).size

                predictions = predict(
                    x[c], y[c], x[q],
                    elevation[c], error[c],
                )

                if selected is not None:

                    name = selected[budget]

                    predictions[
                        "CalibratedPhysicsAware"
                    ] = predictions[name]

                    predictions[
                        "NonnegativePhysicsAware"
                    ] = np.maximum(
                        predictions[name], 0
                    )

                print(
                    "\n", path.stem,
                    region, budget,
                    flush=True,
                )

                for name, pred in predictions.items():

                    assert np.isfinite(pred).all()

                    metrics = evaluate(y[q], pred)

                    rows.append({
                        "date": day,
                        "condition": condition,
                        "epoch": path.stem,
                        "region": region,
                        "context": budget,
                        "model": name,
                        "queries": len(q),
                        "negative_fraction":
                            float(np.mean(pred < 0)),
                        **metrics,
                    })

                    print(
                        f"{name:26s}"
                        f" | RMSE={metrics['rmse']:.6f}"
                    )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(audit),
    )


def select_models(calibration):

    selected = {}

    for budget in BUDGETS:

        subset = calibration[
            (calibration["context"] == budget)
            & calibration["model"].isin(FAMILIES)
        ]

        scores = (
            subset.groupby("model")["rmse"]
            .mean()
            .sort_values()
        )

        selected[budget] = scores.index[0]

        print(
            "\nCalibration budget:", budget
        )

        print(scores.to_string())

        print("Selected:", selected[budget])

    return selected


def reproducibility_check(results):

    references = [
        Path(
            "out/gnss/multiscale_reconstruction/"
            "results.csv"
        ),
        Path(
            "out/gnss/independent_validation/"
            "results.csv"
        ),
    ]

    keys = [
        "epoch", "region", "context", "model"
    ]

    current = results[
        (results["model"] == "TrendResidual")
        & (results["condition"] != "calibration")
    ]

    for path in references:

        if not path.is_file():
            raise FileNotFoundError(path)

        old = pd.read_csv(path)

        old = old[
            old["model"] == "TrendResidual"
        ]

        matched = current.merge(
            old,
            on=keys,
            suffixes=("_new", "_old"),
            validate="one_to_one",
        )

        assert len(matched) == len(old), (
            f"Missing baseline matches: {path}"
        )

        delta = np.abs(
            matched["rmse_new"]
            - matched["rmse_old"]
        )

        print("\nReference:", path)
        print("Matched:", len(matched))
        print("Maximum RMSE difference:", delta.max())

        assert delta.max() < 1e-5, (
            "Baseline reproduction failed"
        )


def run():

    OUT.mkdir(parents=True, exist_ok=True)

    calibration, audit = run_day(*DATES[0])

    selected = select_models(calibration)

    pd.DataFrame([
        {"context": k, "selected_model": v}
        for k, v in selected.items()
    ]).to_csv(
        OUT / "selected_models.csv",
        index=False,
    )

    frames = [calibration]
    audits = [audit]

    for day, condition, folder in DATES[1:]:

        frame, audit = run_day(
            day, condition, folder, selected
        )

        frames.append(frame)
        audits.append(audit)

        pd.concat(
            frames, ignore_index=True
        ).to_csv(
            OUT / "results.csv",
            index=False,
        )

    results = pd.concat(
        frames, ignore_index=True
    )

    reproducibility_check(results)

    diagnostics = pd.concat(
        audits, ignore_index=True
    )

    diagnostics.to_csv(
        OUT / "measurement_audit.csv",
        index=False,
    )

    independent = results[
        results["condition"].isin([
            "reference", "storm_period"
        ])
    ]

    groups = {
        "overall": ["context", "model"],
        "condition": [
            "condition", "context", "model"
        ],
        "regional": [
            "region", "context", "model"
        ],
        "daily": [
            "date", "context", "model"
        ],
    }

    for name, keys in groups.items():

        summary = (
            independent.groupby(keys)
            .agg(
                rmse=("rmse", "mean"),
                mae=("mae", "mean"),
                r2=("r2", "mean"),
                negative_fraction=(
                    "negative_fraction", "mean"
                ),
                cases=("rmse", "size"),
            )
            .reset_index()
        )

        summary.to_csv(
            OUT / f"{name}_summary.csv",
            index=False,
        )

        print(f"\n{name.upper()} RESULTS")

        print(summary.to_string(index=False))

    print("\nMEASUREMENT QUALITY AUDIT")

    print(
        diagnostics.select_dtypes("number")
        .mean()
        .to_string()
    )

    print("\nTotal evaluation records:", len(results))
    print("Saved:", OUT)


if __name__ == "__main__":
    run()

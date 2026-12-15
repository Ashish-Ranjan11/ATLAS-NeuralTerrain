from pathlib import Path

import numpy as np
import pandas as pd

CALIBRATION = Path(
    "out/gnss/coverage_aware_fusion/predictions.csv"
)

VALIDATION = Path(
    "out/gnss/independent_validation/predictions.csv"
)

OUT = Path("out/gnss/predictive_uncertainty")

MODELS = [
    "CalibratedKriging",
    "TrendResidual",
    "GraphConditionedFusion",
]

LEVELS = (0.90, 0.95)
BUDGETS = (500, 3500)

BANDS = [
    "0-100",
    "100-500",
    "500+",
]

MIN_POINTS = 100
MIN_CASES = 5


def load(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    required = {
        "epoch",
        "region",
        "context",
        "nearest_km",
        "truth",
        *MODELS,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    numeric = [
        "context",
        "nearest_km",
        "truth",
        *MODELS,
    ]

    if not np.isfinite(
        frame[numeric].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Non-finite values in {path}"
        )

    if (frame["nearest_km"] < 0).any():
        raise ValueError("Invalid observation distances")

    frame["date"] = (
        frame["epoch"]
        .str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
    )

    if frame["date"].isna().any():
        raise ValueError("Invalid epoch identifiers")

    frame["distance_band"] = pd.cut(
        frame["nearest_km"],
        bins=[0, 100, 500, np.inf],
        labels=BANDS,
        right=False,
        include_lowest=True,
    ).astype(str)

    return frame


def empirical_quantile(errors, level):

    errors = np.asarray(errors, dtype=float)

    if not len(errors):
        raise ValueError("Empty calibration sample")

    return float(
        np.quantile(errors, level, method="higher")
    )


def calibrate(frame):

    rows = []

    for model in MODELS:

        for budget in BUDGETS:

            subset = frame[
                frame["context"] == budget
            ]

            if subset.empty:
                raise ValueError(
                    f"No calibration rows for {budget}"
                )

            for level in LEVELS:

                errors = np.abs(
                    subset[model] - subset["truth"]
                )

                global_q = empirical_quantile(
                    errors, level
                )

                rows.append({
                    "model": model,
                    "context": budget,
                    "level": level,
                    "method": "FixedWidth",
                    "distance_band": "all",
                    "points": len(subset),
                    "cases": len(
                        subset[
                            ["epoch", "region"]
                        ].drop_duplicates()
                    ),
                    "half_width": global_q,
                    "fallback": False,
                })

                for band in BANDS:

                    group = subset[
                        subset["distance_band"] == band
                    ]

                    cases = len(
                        group[
                            ["epoch", "region"]
                        ].drop_duplicates()
                    )

                    fallback = (
                        len(group) < MIN_POINTS
                        or cases < MIN_CASES
                    )

                    if fallback:
                        q = global_q

                    else:
                        q = empirical_quantile(
                            np.abs(
                                group[model]
                                - group["truth"]
                            ),
                            level,
                        )

                    rows.append({
                        "model": model,
                        "context": budget,
                        "level": level,
                        "method": "DistanceConditioned",
                        "distance_band": band,
                        "points": len(group),
                        "cases": cases,
                        "half_width": q,
                        "fallback": fallback,
                    })

    return pd.DataFrame(rows)


def evaluate_intervals(frame, calibration):

    outputs = []

    keys = [
        "date",
        "condition",
        "epoch",
        "region",
        "context",
        "distance_band",
        "nearest_km",
        "truth",
    ]

    for model in MODELS:

        for budget in BUDGETS:

            subset = frame[
                frame["context"] == budget
            ].copy()

            for level in LEVELS:

                for method in [
                    "FixedWidth",
                    "DistanceConditioned",
                ]:

                    config = calibration[
                        (calibration["model"] == model)
                        & (calibration["context"] == budget)
                        & (calibration["level"] == level)
                        & (calibration["method"] == method)
                    ]

                    lookup = config.set_index(
                        "distance_band"
                    )["half_width"].to_dict()

                    if method == "FixedWidth":

                        half_width = np.full(
                            len(subset),
                            lookup["all"],
                        )

                    else:

                        half_width = (
                            subset["distance_band"]
                            .map(lookup)
                            .to_numpy(dtype=float)
                        )

                    if not np.isfinite(half_width).all():
                        raise ValueError(
                            "Missing interval calibration"
                        )

                    prediction = subset[
                        model
                    ].to_numpy(dtype=float)

                    truth = subset[
                        "truth"
                    ].to_numpy(dtype=float)

                    lower = prediction - half_width
                    upper = prediction + half_width

                    covered = (
                        (truth >= lower)
                        & (truth <= upper)
                    )

                    alpha = 1 - level

                    # Interval score penalizes excessive
                    # width and observations outside bounds.

                    score = (
                        upper - lower
                        + (2 / alpha)
                        * np.maximum(lower - truth, 0)
                        + (2 / alpha)
                        * np.maximum(truth - upper, 0)
                    )

                    result = subset[keys].copy()

                    result["model"] = model
                    result["method"] = method
                    result["level"] = level
                    result["prediction"] = prediction
                    result["lower"] = lower
                    result["upper"] = upper
                    result["covered"] = covered
                    result["width"] = upper - lower
                    result["interval_score"] = score
                    result["absolute_error"] = np.abs(
                        prediction - truth
                    )

                    outputs.append(result)

    return pd.concat(outputs, ignore_index=True)


def summarize(frame, keys):

    result = (
        frame.groupby(keys, observed=True)
        .agg(
            points=("covered", "size"),
            coverage=("covered", "mean"),
            mean_width=("width", "mean"),
            interval_score=("interval_score", "mean"),
            mae=("absolute_error", "mean"),
        )
        .reset_index()
    )

    result["coverage_pct"] = (
        100 * result["coverage"]
    )

    result["coverage_gap_pp"] = (
        100 * (
            result["coverage"] - result["level"]
        )
    )

    return result


def run():

    OUT.mkdir(parents=True, exist_ok=True)

    development = load(CALIBRATION)
    independent = load(VALIDATION)

    if "condition" not in independent.columns:
        raise ValueError("Missing condition labels")

    assert set(development["date"]) == {
        "2024-05-11"
    }

    assert set(independent["date"]) == {
        "2024-03-17",
        "2024-03-24",
        "2024-10-10",
        "2024-10-13",
    }

    assert not (
        set(development["date"])
        & set(independent["date"])
    )

    print("Calibration records:", len(development))
    print("Validation records:", len(independent))

    calibration = calibrate(development)

    calibration.to_csv(
        OUT / "interval_calibration.csv",
        index=False,
    )

    print("\nCALIBRATED INTERVALS")
    print(calibration.to_string(index=False))

    predictions = evaluate_intervals(
        independent,
        calibration,
    )

    predictions.to_csv(
        OUT / "prediction_intervals.csv.gz",
        index=False,
        compression="gzip",
    )

    base_keys = [
        "context",
        "model",
        "method",
        "level",
    ]

    groups = {
        "overall": base_keys,
        "daily": base_keys + ["date"],
        "condition": base_keys + ["condition"],
        "regional": base_keys + ["region"],
        "distance": base_keys + ["distance_band"],
    }

    for name, keys in groups.items():

        summary = summarize(
            predictions,
            keys,
        )

        summary.to_csv(
            OUT / f"{name}_summary.csv",
            index=False,
        )

        if name == "overall":

            print("\nOVERALL UNCERTAINTY RESULTS")

            print(summary[[
                "context",
                "model",
                "method",
                "level",
                "coverage_pct",
                "mean_width",
                "interval_score",
            ]].to_string(index=False))

        elif name == "condition":

            print("\nTREND RESIDUAL BY CONDITION")

            print(summary[
                summary["model"] == "TrendResidual"
            ].to_string(index=False))

    # Give each region-epoch case equal weight
    # as a separate diagnostic.

    cases = summarize(
        predictions,
        base_keys + [
            "date", "epoch", "region"
        ],
    )

    cases.to_csv(
        OUT / "case_metrics.csv",
        index=False,
    )

    balanced = (
        cases.groupby(base_keys)
        .agg(
            cases=("coverage", "size"),
            mean_case_coverage=("coverage", "mean"),
            mean_case_width=("mean_width", "mean"),
            mean_case_score=("interval_score", "mean"),
        )
        .reset_index()
    )

    balanced.to_csv(
        OUT / "case_balanced_summary.csv",
        index=False,
    )

    print("\nCASE-BALANCED RESULTS")
    print(balanced.to_string(index=False))

    print("\nInterval evaluation rows:", len(predictions))
    print("Saved:", OUT)


if __name__ == "__main__":
    run()

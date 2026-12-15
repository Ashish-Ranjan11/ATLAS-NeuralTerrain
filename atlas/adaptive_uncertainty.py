from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from atlas import multiscale_reconstruction as multi

from atlas.coverage_aware_fusion import (
    statistical_experts,
)

from atlas.spatial_baselines import arc_distance


OUT = Path("out/gnss/adaptive_uncertainty")

DEVELOPMENT = Path(
    "out/gnss/coverage_aware_fusion/predictions.csv"
)

VALIDATION = Path(
    "out/gnss/independent_validation/predictions.csv"
)

DEVELOPMENT_DATA = Path("out/gnss/real_los")

VALIDATION_DATA = Path(
    "out/gnss/independent_observations"
)

SEED = 42
BLOCK_RADIUS = 750
BLOCKS = 6
LEVELS = (0.90, 0.95)
BANDS = ("0-100", "100-500", "500+")


def quantile(x, level):

    return float(
        np.quantile(
            np.asarray(x),
            level,
            method="higher",
        )
    )


def context_difficulty(x, y, budget):

    rng = np.random.default_rng(SEED)

    anchors = rng.choice(
        len(x),
        BLOCKS,
        replace=False,
    )

    errors = []
    fallback_blocks = 0

    for anchor in anchors:

        distance = arc_distance(
            np.linalg.norm(
                x - x[anchor],
                axis=1,
            )
        )

        hidden = np.flatnonzero(
            distance <= BLOCK_RADIUS
        )

        # Sparse context fallback.
        if len(hidden) < 8:

            hidden = np.argsort(distance)[:8]

            fallback_blocks += 1

        context = np.setdiff1d(
            np.arange(len(x)),
            hidden,
        )

        if len(context) < 16:
            continue

        query = rng.choice(
            hidden,
            min(64, len(hidden)),
            replace=False,
        )

        assert not np.intersect1d(
            context, query
        ).size

        _, prediction = statistical_experts(
            x[context],
            y[context],
            x[query],
            budget,
        )

        errors.extend(
            np.abs(
                prediction - y[query]
            ).tolist()
        )

    if not errors:
        raise RuntimeError(
            "Unable to estimate context difficulty"
        )

    errors = np.asarray(errors)

    if not np.isfinite(errors).all():
        raise RuntimeError(
            "Non-finite context validation error"
        )

    scale = max(
        0.5,
        quantile(errors, 0.75),
    )

    return scale, len(errors), fallback_blocks


def attach_difficulty(path, data, dates):

    frame = pd.read_csv(path)

    frame["date"] = frame["epoch"].str.extract(
        r"(\d{4}-\d{2}-\d{2})"
    )[0]

    assert set(frame["date"]) == set(dates)

    if "condition" not in frame.columns:
        frame["condition"] = "development"

    groups = frame.groupby([
        "epoch",
        "region",
        "context",
    ])

    outputs = []
    diagnostics = []

    multi.DATA = data

    for day in dates:

        for epoch, region, budget, x, y, q, truth in (
            multi.cases(day)
        ):

            key = (epoch, region, budget)

            subset = groups.get_group(key).copy()

            assert len(subset) == len(truth)

            np.testing.assert_allclose(
                subset["truth"].to_numpy(),
                truth,
                rtol=1e-6,
                atol=1e-5,
            )

            nearest, _ = cKDTree(x).query(q)

            nearest = arc_distance(nearest)

            np.testing.assert_allclose(
                subset["nearest_km"].to_numpy(),
                nearest,
                rtol=1e-6,
                atol=1e-4,
            )

            scale, n, fallbacks = context_difficulty(
                x, y, budget
            )

            subset["difficulty"] = scale

            subset["distance_band"] = pd.cut(
                nearest,
                bins=[0, 100, 500, np.inf],
                labels=BANDS,
                right=False,
            ).astype(str)

            subset["error"] = np.abs(
                subset["truth"]
                - subset["TrendResidual"]
            )

            diagnostics.append({
                "date": day,
                "epoch": epoch,
                "region": region,
                "context": budget,
                "condition": subset["condition"].iloc[0],
                "difficulty": scale,
                "context_validation_records": n,
                "fallback_blocks": fallbacks,
            })

            outputs.append(subset)

            print(
                epoch,
                region,
                budget,
                "| Difficulty:", round(scale, 4),
                "| Context validation:", n,
                flush=True,
            )

    result = pd.concat(
        outputs,
        ignore_index=True,
    )

    assert len(result) == len(frame)

    return result, pd.DataFrame(diagnostics)


def calibrate(frame):

    rows = []

    for budget in (500, 3500):

        context = frame[
            frame["context"] == budget
        ]

        for level in LEVELS:

            fixed = quantile(
                context["error"],
                level,
            )

            rows.append({
                "context": budget,
                "level": level,
                "method": "FixedWidth",
                "distance_band": "all",
                "quantile": fixed,
            })

            for band in BANDS:

                subset = context[
                    context["distance_band"] == band
                ]

                cases = len(
                    subset[
                        ["epoch", "region"]
                    ].drop_duplicates()
                )

                if len(subset) < 100 or cases < 5:
                    subset = context

                distance_q = quantile(
                    subset["error"],
                    level,
                )

                adaptive_q = quantile(
                    subset["error"]
                    / subset["difficulty"],
                    level,
                )

                rows.extend([
                    {
                        "context": budget,
                        "level": level,
                        "method": "DistanceConditioned",
                        "distance_band": band,
                        "quantile": distance_q,
                    },
                    {
                        "context": budget,
                        "level": level,
                        "method": "ContextAdaptive",
                        "distance_band": band,
                        "quantile": adaptive_q,
                    },
                ])

    return pd.DataFrame(rows)


def evaluate(frame, calibration):

    rows = []

    keys = [
        "date",
        "epoch",
        "region",
        "context",
        "condition",
    ]

    for key, case in frame.groupby(keys):

        date, epoch, region, budget, condition = key

        errors = case["error"].to_numpy()

        for level in LEVELS:

            for method in (
                "FixedWidth",
                "DistanceConditioned",
                "ContextAdaptive",
            ):

                config = calibration[
                    (calibration["context"] == budget)
                    & (calibration["level"] == level)
                    & (calibration["method"] == method)
                ]

                lookup = config.set_index(
                    "distance_band"
                )["quantile"].to_dict()

                if method == "FixedWidth":

                    half_width = np.full(
                        len(case),
                        lookup["all"],
                    )

                else:

                    half_width = (
                        case["distance_band"]
                        .map(lookup)
                        .to_numpy(dtype=float)
                    )

                    if method == "ContextAdaptive":

                        half_width = (
                            half_width
                            * case["difficulty"].to_numpy()
                        )

                assert np.isfinite(half_width).all()

                covered = errors <= half_width

                width = 2 * half_width

                score = (
                    width
                    + 2 / (1 - level)
                    * np.maximum(
                        errors - half_width,
                        0,
                    )
                )

                rows.append({
                    "date": date,
                    "epoch": epoch,
                    "region": region,
                    "condition": condition,
                    "context": budget,
                    "level": level,
                    "method": method,
                    "points": len(case),
                    "covered": int(covered.sum()),
                    "width_sum": float(width.sum()),
                    "score_sum": float(score.sum()),
                    "case_coverage": float(
                        covered.mean()
                    ),
                })

    return pd.DataFrame(rows)


def summarize(frame, keys):

    summary = (
        frame.groupby(keys)
        .agg(
            points=("points", "sum"),
            covered=("covered", "sum"),
            width_sum=("width_sum", "sum"),
            score_sum=("score_sum", "sum"),
            cases=("points", "size"),
            balanced_coverage=(
                "case_coverage", "mean"
            ),
        )
        .reset_index()
    )

    summary["coverage_pct"] = (
        100 * summary["covered"]
        / summary["points"]
    )

    summary["mean_width"] = (
        summary["width_sum"]
        / summary["points"]
    )

    summary["interval_score"] = (
        summary["score_sum"]
        / summary["points"]
    )

    summary["balanced_coverage_pct"] = (
        100 * summary["balanced_coverage"]
    )

    summary["coverage_gap_pp"] = (
        summary["coverage_pct"]
        - 100 * summary["level"]
    )

    return summary.drop(columns=[
        "covered",
        "width_sum",
        "score_sum",
        "balanced_coverage",
    ])


def run():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nDEVELOPMENT CALIBRATION")

    development, dev_diagnostics = attach_difficulty(
        DEVELOPMENT,
        DEVELOPMENT_DATA,
        ["2024-05-11"],
    )

    calibration = calibrate(development)

    calibration.to_csv(
        OUT / "calibration.csv",
        index=False,
    )

    dev_diagnostics.to_csv(
        OUT / "development_difficulty.csv",
        index=False,
    )

    print("\nFROZEN CALIBRATION")
    print(calibration.to_string(index=False))

    print("\nCROSS-DATE EVALUATION")

    validation, diagnostics = attach_difficulty(
        VALIDATION,
        VALIDATION_DATA,
        [
            "2024-03-17",
            "2024-03-24",
            "2024-10-10",
            "2024-10-13",
        ],
    )

    diagnostics.to_csv(
        OUT / "validation_difficulty.csv",
        index=False,
    )

    case_metrics = evaluate(
        validation,
        calibration,
    )

    case_metrics.to_csv(
        OUT / "case_metrics.csv",
        index=False,
    )

    keys = [
        "context",
        "method",
        "level",
    ]

    for name, group in {
        "overall": keys,
        "condition": keys + ["condition"],
        "daily": keys + ["date"],
        "regional": keys + ["region"],
    }.items():

        summary = summarize(
            case_metrics,
            group,
        )

        summary.to_csv(
            OUT / f"{name}_summary.csv",
            index=False,
        )

        if name in ("overall", "condition"):

            print(f"\n{name.upper()} RESULTS")

            print(summary.to_string(index=False))

    print("\nCONTEXT DIFFICULTY BY CONDITION")

    print(
        diagnostics.groupby([
            "condition", "context"
        ])["difficulty"]
        .agg(["mean", "median", "min", "max"])
        .to_string()
    )

    print("\nEvaluation cases:", len(case_metrics))
    print("Saved:", OUT)


if __name__ == "__main__":
    run()

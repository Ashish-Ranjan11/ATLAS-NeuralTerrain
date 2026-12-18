"""Publish compact ATLAS temporal experiment artifacts from local outputs.

No model training, no Git operations, no raw observations or checkpoints copied.
Run from repository root: python scripts/publish_temporal_results.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUMMARY = ("overall_summary.csv", "daily_summary.csv", "condition_summary.csv", "regional_summary.csv")
FILES = {
    "spatiotemporal_reconstruction": (
        *SUMMARY, "results.csv", "calibration_results.csv", "calibration_summary.csv",
        "configuration.json", "paired_comparisons.csv",
    ),
    "adaptive_temporal_fusion": (
        *SUMMARY, "results.csv", "gate_decisions.csv", "gate_summary.csv",
        "configuration.json", "paired_comparisons.csv",
    ),
    "spatiotemporal_uncertainty": (
        *SUMMARY, "case_interval_metrics.csv", "interval_calibration.csv", "configuration.json",
    ),
}
COUNTS = {
    "spatiotemporal_reconstruction": ("results.csv", 852),
    "adaptive_temporal_fusion": ("results.csv", 994),
    "spatiotemporal_uncertainty": ("case_interval_metrics.csv", 3408),
}
MODELS = [
    ("TrendResidual", "Spatial trend residual"),
    ("CausalTemporalFusion", "Fixed temporal fusion"),
    ("ContextAdaptiveTemporal", "Context-adaptive temporal"),
]
METHODS = [
    ("FixedWidth", "Fixed width", "#475569"),
    ("DistanceConditioned", "Distance-conditioned", "#64748b"),
    ("ContextAdaptive", "Context-adaptive", "#2563eb"),
    ("TemporalDisagreement", "Temporal disagreement", "#0d9488"),
]
CHART_NAMES = ("temporal_reconstruction_rmse.png", "spatiotemporal_interval_tradeoff.png")


def value(frame, budget, model, column, method=None, level=None):
    sub = frame[(frame.context == budget) & (frame.model == model)]
    if method is not None:
        sub = sub[(sub.method == method) & np.isclose(sub.level, level)]
    if len(sub) != 1:
        raise ValueError(f"Expected one summary row: {budget}, {model}, {method}, {level}")
    result = float(sub[column].iloc[0])
    if not np.isfinite(result):
        raise ValueError(f"Non-finite summary value: {column}")
    return result


def make_figures(point, interval, assets):
    assets.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#172033", "text.color": "#172033"})
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=180)
    positions = np.arange(len(MODELS))
    colors = ["#64748b", "#2563eb", "#0d9488"]
    for i, budget in enumerate((500, 3500)):
        vals = [value(point, budget, model, "rmse") for model, _ in MODELS]
        bars = ax.bar(positions + (i - .5) * .34, vals, width=.31,
                      color=colors, alpha=1 if i == 0 else .62,
                      hatch=None if i == 0 else "//", edgecolor="white", linewidth=.7)
        ax.bar_label(bars, labels=[f"{x:.4f}" for x in vals], padding=3, fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#64748b", label="500 observations"),
                       Patch(facecolor="#64748b", alpha=.62, hatch="//", label="3,500 observations")],
              frameon=False, loc="upper right", ncol=2)
    ax.set_xticks(positions, [label for _, label in MODELS])
    ax.set_ylabel("Mean case RMSE (TECU)")
    ax.set_ylim(0, 3.45)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.set_title("Causal temporal reconstruction | matched regional gaps", loc="left",
                 fontweight="bold", pad=16)
    fig.text(.12, .02, "Five historical dates • 71 region–epoch cases per budget • lower is better",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=[0, .06, 1, 1])
    fig.savefig(assets / CHART_NAMES[0], bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=180, sharey=True)
    for ax, budget in zip(axes, (500, 3500)):
        ys = np.arange(len(METHODS))
        coverage = [value(interval, budget, "ContextAdaptiveTemporal", "coverage_pct", m, .95)
                    for m, _, _ in METHODS]
        widths = [value(interval, budget, "ContextAdaptiveTemporal", "mean_width", m, .95)
                  for m, _, _ in METHODS]
        for j, ((_, label, color), c, w) in enumerate(zip(METHODS, coverage, widths)):
            ax.scatter(w, ys[j], s=100, color=color, zorder=3)
            ax.annotate(f"{w:.2f} | {c:.2f}%", (w, ys[j]), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=9, color=color)
        ax.set_yticks(ys, [label for _, label, _ in METHODS])
        ax.set_xlim(0, 23)
        ax.set_xlabel("Mean interval width (TECU)")
        ax.set_title(f"{budget:,} context observations", fontweight="bold", loc="left")
        ax.grid(axis="x", alpha=.18)
        ax.set_ylim(3.55, -.55)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Nominal 95% intervals | context-adaptive temporal estimator",
                 fontsize=15, fontweight="bold", x=.055, ha="left")
    fig.text(.055, .025, "Labels: width in TECU | empirical coverage. Coverage is measured on calibration-distance-supported points.",
             fontsize=10, color="#475569")
    fig.tight_layout(rect=[0, .065, 1, .92])
    fig.savefig(assets / CHART_NAMES[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "README.md").is_file():
        raise FileNotFoundError("Expected repository root with README.md")
    source = root / "out/gnss"
    destination = root / "results/gnss"
    assets = root / "docs/assets"
    missing = [str(source / experiment / filename) for experiment, files in FILES.items()
               for filename in files if not (source / experiment / filename).is_file()]
    if missing:
        raise FileNotFoundError("Missing full-run artifacts (nothing copied):\n" + "\n".join(missing))
    for experiment, (filename, expected) in COUNTS.items():
        actual = len(pd.read_csv(source / experiment / filename))
        if actual != expected:
            raise ValueError(f"{experiment}: expected {expected} documented rows, got {actual}; review README before publishing")
    point = pd.read_csv(source / "adaptive_temporal_fusion/overall_summary.csv")
    interval = pd.read_csv(source / "spatiotemporal_uncertainty/overall_summary.csv")
    # Verify the actual run corresponds to the README's documented metrics.
    expected = {500: (2.787388, 2.879049, 2.802071),
                3500: (2.411812, 2.351854, 2.334239)}
    for budget, values in expected.items():
        actual = [value(point, budget, model, "rmse") for model, _ in MODELS]
        if not np.allclose(actual, values, atol=5e-6, rtol=0):
            raise ValueError(f"Point results differ from documented run at budget {budget}")
    expected_coverage = {500: [96.404700, 96.363194, 93.201563, 92.311325],
                         3500: [97.456985, 97.645780, 96.219803, 96.162593]}
    for budget, values in expected_coverage.items():
        actual = [value(interval, budget, "ContextAdaptiveTemporal", "coverage_pct", method, .95)
                  for method, _, _ in METHODS]
        if not np.allclose(actual, values, atol=5e-6, rtol=0):
            raise ValueError(f"Interval results differ from documented run at budget {budget}")
    make_figures(point, interval, assets)
    copied = []
    for experiment, files in FILES.items():
        target = destination / experiment
        target.mkdir(parents=True, exist_ok=True)
        for filename in files:
            path = target / filename
            shutil.copy2(source / experiment / filename, path)
            copied.append(path)
    copied.extend(assets / name for name in CHART_NAMES)
    manifest = {str(p.relative_to(root)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in copied}
    (destination / "temporal_release_manifest.json").write_text(
        json.dumps({"source": "local completed benchmark CSVs", "artifacts": manifest}, indent=2) + "\n"
    )
    print(f"Published {len(copied)} curated artifacts locally; no raw data or Git changes.")
    for path in copied[-2:]:
        print(path.relative_to(root))


if __name__ == "__main__":
    main()

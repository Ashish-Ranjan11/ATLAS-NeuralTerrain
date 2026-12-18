"""Context-only spatial-block cross-validation for causal temporal fusion."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import spatiotemporal_reconstruction as temporal

BLOCK_RADIUS_KM = 750.0
EARTH_RADIUS_KM = 6371.0088
MAX_BLOCKS = 4
MIN_BLOCKS = 3
MIN_HIDDEN = 8
MAX_HIDDEN = 64
MIN_CONTEXT = 16
MIN_RELATIVE_GAIN = 0.05
SEED = 42


@dataclass(frozen=True)
class Gate:
    frame: str
    alpha: float
    blocks: int
    cv_queries: int
    baseline_rmse: float
    selected_rmse: float
    winning_blocks: int
    reason: str


def within_radius(points, center, radius_km=BLOCK_RADIUS_KM):
    return np.asarray(points) @ np.asarray(center) >= np.cos(radius_km / EARTH_RADIUS_KM)


def fallback(blocks, queries, baseline, reason):
    return Gate("spatial", 0.0, blocks, queries, baseline, baseline, 0, reason)


def validation_blocks(x, history, now, seed=SEED):
    """Hide disjoint geographic blocks in current and historical context."""
    if not temporal.valid_history(history, now):
        raise ValueError("History must be the immediately preceding two-hour epoch")
    rng = np.random.default_rng(seed)
    lag_hours = (now - history.epoch).total_seconds() / 3600
    centers = []
    for anchor in rng.permutation(len(x))[:256]:
        center = x[anchor]
        if any(within_radius(center[None], c, 2 * BLOCK_RADIUS_KM)[0] for c in centers):
            continue
        hidden = within_radius(x, center)
        hcenter = temporal.prior_coordinates(center[None], "geographic", lag_hours)[0]
        old_hidden = within_radius(history.x, hcenter)
        if (hidden.sum() < MIN_HIDDEN or (~hidden).sum() < MIN_CONTEXT
                or (~old_hidden).sum() < MIN_CONTEXT):
            continue
        query = np.flatnonzero(hidden)
        if len(query) > MAX_HIDDEN:
            query = rng.choice(query, MAX_HIDDEN, replace=False)
        centers.append(center)
        yield np.flatnonzero(~hidden), query, np.flatnonzero(~old_hidden)
        if len(centers) == MAX_BLOCKS:
            break


def choose_gate(block_scores, query_count):
    """Select from a fixed blend grid; require both mean gain and block consistency."""
    blocks = len(block_scores)
    if not blocks:
        return fallback(0, query_count, float("nan"), "insufficient_blocks")
    baseline = np.array([b[("spatial", 0.0)] for b in block_scores])
    base_mean = float(baseline.mean())
    if blocks < MIN_BLOCKS:
        return fallback(blocks, query_count, base_mean, "insufficient_blocks")
    if not np.isfinite(base_mean) or base_mean <= 0:
        return fallback(blocks, query_count, base_mean, "invalid_baseline")
    eligible = []
    for frame in temporal.FRAMES:
        for alpha in temporal.ALPHAS:
            if alpha == 0:
                continue
            scores = np.array([b[(frame, alpha)] for b in block_scores])
            avg = float(scores.mean())
            wins = int(np.sum(scores < baseline))
            if (np.isfinite(avg) and avg <= (1 - MIN_RELATIVE_GAIN) * base_mean
                    and wins >= int(np.ceil(2 * blocks / 3))):
                eligible.append((avg, alpha, frame, wins))
    if not eligible:
        return fallback(blocks, query_count, base_mean, "no_consistent_gain")
    avg, alpha, frame, wins = min(eligible)
    return Gate(frame, alpha, blocks, query_count, base_mean, avg, wins, "validated_temporal_gain")


def select_gate(x, y, history, now, predict, seed=SEED):
    """Only observed current/history labels enter selection; no target query input."""
    scores = []
    queries = 0
    for context, target, old_context in validation_blocks(x, history, now, seed):
        fold_history = temporal.History(
            history.epoch, history.x[old_context], history.y[old_context]
        )
        models = temporal.candidates(
            x[context], y[context], x[target], fold_history, now, predict
        )
        truth = y[target]
        static = models["TrendResidual"]
        block = {("spatial", 0.0): temporal.metrics(truth, static)["rmse"]}
        for frame in temporal.FRAMES:
            for alpha in temporal.ALPHAS:
                if alpha > 0:
                    prediction = temporal.blend(static, models[f"Innovation_{frame}"], alpha)
                    block[(frame, alpha)] = temporal.metrics(truth, prediction)["rmse"]
        scores.append(block)
        queries += len(target)
    return choose_gate(scores, queries)


def adaptive_prediction(models, gate):
    static = models["TrendResidual"]
    if gate.alpha == 0:
        return static.copy()
    return temporal.blend(static, models[f"Innovation_{gate.frame}"], gate.alpha)


def read_frozen(path, multi):
    config = json.loads(path.read_text())
    expected = {
        "calibration_date": temporal.CALIBRATION_DATE,
        "lag_hours": 2, "seed": multi.SEED, "region_radius_km": multi.RADIUS,
        "spatial_scale_km": temporal.CONFIG[0], "spatial_nugget": temporal.CONFIG[1],
        "current_context_budgets": list(temporal.BUDGETS),
        "prior_context_budgets": list(temporal.BUDGETS),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Frozen configuration mismatch: {key}")
    selected = {int(k): v for k, v in config["selected"].items()}
    if set(selected) != set(temporal.BUDGETS):
        raise ValueError("Frozen configuration is missing a context budget")
    for item in selected.values():
        if item["frame"] not in temporal.FRAMES or item["alpha"] not in temporal.ALPHAS:
            raise ValueError("Invalid frozen blend")
    return selected


def scan_cases(multi, day, condition, data, predict, frozen):
    multi.DATA = data
    history = {}
    history_count = 0
    for epoch, region, budget, x, y, q, truth in multi.cases(day):
        now = temporal.epoch_time(epoch)
        key = (region, budget)
        previous = history.get(key)
        if previous is not None and now <= previous.epoch:
            raise RuntimeError("Non-increasing history timestamps")
        history[key] = temporal.History(now, x.copy(), y.copy())
        if not temporal.valid_history(previous, now):
            continue
        assert previous is not None
        gate = select_gate(x, y, previous, now, predict)
        models = temporal.candidates(x, y, q, previous, now, predict)
        fixed = frozen[budget]
        models["CausalTemporalFusion"] = temporal.blend(
            models["TrendResidual"], models[f"Innovation_{fixed['frame']}"], fixed["alpha"]
        )
        models["ContextAdaptiveTemporal"] = adaptive_prediction(models, gate)
        date_key = {"date": day, "condition": condition, "epoch": epoch,
                    "region": region, "context": budget, "queries": len(truth),
                    "previous_epoch": previous.epoch.isoformat()}
        rows = [{**date_key, "model": name, **temporal.metrics(truth, pred)}
                for name, pred in models.items()]
        decision = {**date_key, **vars(gate)}
        history_count += 1
        print(f"{day} {epoch} {region} {budget}: {gate.frame} alpha={gate.alpha:.2f} "
              f"blocks={gate.blocks} ({gate.reason})", flush=True)
        yield rows, decision
    if not history_count:
        raise RuntimeError(f"No matched cases for {day}")


def check_reproduction(results, reference, dates):
    """The six established comparators must reproduce the previous benchmark."""
    keys = ["date", "epoch", "region", "context", "model"]
    columns = keys + ["rmse", "queries"]
    current = results[results.model != "ContextAdaptiveTemporal"][columns]
    old = reference[reference.date.isin(dates)][columns]
    joined = current.merge(old, on=keys, how="outer", suffixes=("_new", "_old"),
                           indicator=True, validate="one_to_one")
    if (not (joined["_merge"] == "both").all()
            or not np.array_equal(joined.queries_new, joined.queries_old)
            or not np.allclose(joined.rmse_new, joined.rmse_old, rtol=1e-6, atol=1e-5)):
        raise RuntimeError("Matched comparator reproduction failed; inspect the original run and inputs")
    return len(joined)


def export(results, decisions, out):
    temporal.write_summaries(results, out)
    decisions.to_csv(out / "gate_decisions.csv", index=False)
    paired = pd.read_csv(out / "paired_comparisons.csv")
    baseline = paired.TrendResidual.replace(0, np.nan)
    paired["adaptive_improvement_pct"] = 100 * (baseline - paired.ContextAdaptiveTemporal) / baseline
    paired["adaptive_win"] = paired.ContextAdaptiveTemporal < paired.TrendResidual
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    counts = (decisions.groupby(["context", "frame", "alpha", "reason"], as_index=False)
              .agg(cases=("reason", "size")))
    counts.to_csv(out / "gate_summary.csv", index=False)
    print("\nGATE SUMMARY\n" + counts.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-data", type=Path, default=Path("out/gnss/real_los"))
    parser.add_argument("--validation-data", type=Path, default=Path("out/gnss/independent_observations"))
    parser.add_argument("--reference", type=Path, default=Path("out/gnss/spatiotemporal_reconstruction"))
    parser.add_argument("--out", type=Path, default=Path("out/gnss/adaptive_temporal_fusion"))
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()

    from atlas import multiscale_reconstruction as multi

    if args.out.resolve() == args.reference.resolve():
        raise ValueError("Output must not overwrite the reference experiment")
    frozen = read_frozen(args.reference / "configuration.json", multi)
    reference = pd.read_csv(args.reference / "results.csv")
    dates = {"2024-05-11": temporal.DATES["2024-05-11"]} if args.development_only else temporal.DATES
    paths = {day: args.development_data if day == "2024-05-11" else args.validation_data for day in dates}
    missing = [str(root / f"observations_{day}T{hour:02d}-00-00.csv")
               for day, root in paths.items() for hour in range(0, 24, 2)
               if not (root / f"observations_{day}T{hour:02d}-00-00.csv").is_file()]
    if missing:
        raise FileNotFoundError("Missing snapshots:\n" + "\n".join(missing))
    if not set(dates).issubset(set(reference.date)):
        raise ValueError("Run the original full spatiotemporal experiment before adaptive evaluation")
    args.out.mkdir(parents=True, exist_ok=True)

    def predict(x, y, q):
        return multi.predict(x, y, q, [temporal.CONFIG])["TrendResidual_L1200_N0.1"]

    records, decisions, completed = [], [], []
    for day, condition in dates.items():
        print("\nEVALUATION:", day, condition, flush=True)
        for rows, decision in scan_cases(multi, day, condition, paths[day], predict, frozen):
            records.extend(rows)
            decisions.append(decision)
        completed.append(day)
        results = pd.DataFrame(records)
        matched = check_reproduction(results, reference, completed)
        print("REPRODUCED COMPARATORS:", matched, flush=True)
        export(results, pd.DataFrame(decisions), args.out)
    (args.out / "configuration.json").write_text(json.dumps({
        "strategy": "context_only_geographic_block_cross_validation",
        "min_blocks": MIN_BLOCKS, "max_blocks": MAX_BLOCKS,
        "block_radius_km": BLOCK_RADIUS_KM, "min_hidden": MIN_HIDDEN,
        "max_hidden": MAX_HIDDEN, "min_relative_gain": MIN_RELATIVE_GAIN,
        "min_win_fraction": "2/3 rounded up", "seed": SEED,
        "frozen_comparator": frozen, "dates": dates,
        "matched_comparator_rows": matched,
    }, indent=2) + "\n")
    print("\nBENCHMARK COMPLETE:", len(records), "model-case evaluations")
    print("SAVED:", args.out)


if __name__ == "__main__":
    main()

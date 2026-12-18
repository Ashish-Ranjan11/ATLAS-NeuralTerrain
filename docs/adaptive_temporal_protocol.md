# Context-adaptive temporal fusion

The initial causal benchmark comprised 852 model-case evaluations (71 cases
per budget, five dates). Mean RMSE (TECU) for fixed temporal fusion was
2.879049 versus 2.787388 for spatial reconstruction at 500 current context
observations, and 2.351854 versus 2.411812 at 3,500. The counts are matched
model evaluations, not independent trials. Historical context is additional
information, not cost-matched with a single-snapshot baseline.

The new gate selects temporal information without seeing withheld target
values or coordinates. For each case, create up to four disjoint 750 km
pseudo-gaps centered on observed current points (deterministic seed 42).
Remove the corresponding Earth-fixed mask from historical context as well.
Use up to 64 currently observed points per fold as pseudo-targets; remove
the entire block before prediction. Compare static reconstruction and all
nonzero fixed weights of both temporal innovation coordinate frames.
Only accept a temporal candidate with at least 5% improvement in mean
block RMSE and strictly lower RMSE on at least two thirds of blocks (rounded
up). Otherwise use static reconstruction, including when fewer than three
usable blocks exist. The 5% threshold and number of folds are explicit
heuristics specified before running this experiment, not learned from
outer targets. This is a conservative selection rule, not an error guarantee.

Run:

    python -m atlas.adaptive_temporal_fusion --development-only
    python -m atlas.adaptive_temporal_fusion

The original causal experiment must have been run to produce its frozen
configuration and full reference results. The new module verifies the
same cases, query counts and RMSE values for all six original comparators
before exporting any new summaries. It records decisions, pseudo-validation
scores and paired improvements in a separate output directory. No existing
results or source files are replaced.

All five historical evaluation dates have already been inspected, so they
are retrospective development tests for this new adaptive hypothesis.
Pseudo-validation coverage may differ from the real withheld region,
especially at sparse coverage. Report gate fallback frequency as well as
mean errors, storm/reference performance and paired case changes. Freeze
the complete rule before testing on new dates.

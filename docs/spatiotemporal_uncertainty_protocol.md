# Spatiotemporal prediction uncertainty

The context-adaptive temporal fusion experiment reproduced all 852 original
model-case results, adding 142 adaptive evaluations. Mean RMSE was 2.802071
and 2.334239 TECU on 500 and 3,500 current-context observations, respectively.
The adaptive gate used history in 24 and 13 cases respectively.

This experiment compares three fixed point estimators (spatial, frozen temporal,
and context-adaptive temporal). For each, calibrate four symmetric empirical
interval methods using May 10 only at 90% and 95% nominal levels:

- Fixed width: absolute error pooled per context budget/model.
- Distance conditioned: empirical error quantile in nearest-current-observation
  distance bands (0–100, 100–500, 500+ km).
- Context adaptive: distance-band quantile of errors normalized by spatial
  block cross-validation RMSE. Use a robust current-context MAD fallback if
  that RMSE is unavailable; floor the scale at 0.5 TECU.
- Temporal disagreement: distance-band quantile of errors normalized by
  sqrt(difficulty^2 + (solar innovation - spatial prediction)^2).

All scales use only observed context/history and query geometry. The
disagreement formula and distance bins are predefined experimental heuristics,
not learned on the evaluation dates. For sparse calibration bands (<100
points or fewer than five region-epoch cases) use the budget/model/method
global calibration scores. Use a conservative finite-sample order statistic
on absolute normalized residuals. Due to correlated observations and date
shifts these are empirical intervals, not guaranteed conformal coverage.

Only distances within the calibration maximum per budget are supported.
All methods and models share the same support mask; coverage, width and
interval score are computed over supported points. Unsupported fractions
and case-balanced coverage are also reported. Intervals are untruncated
symmetric bounds for comparison, not a physical positivity guarantee.

May 10 was also used to tune the frozen temporal comparator; its calibration
residuals therefore are not an independent calibration set for that method.
The five previously evaluated dates are retrospective tests; reserve new
dates for final validation and preferably separate calibration from
point-estimator selection before claiming transferable intervals.

Run after completing the full adaptive temporal experiment:

    python -m atlas.spatiotemporal_uncertainty

The module recalculates and verifies all seven comparator RMSEs and query
counts against the adaptive benchmark before exporting each date's results.
Outputs are written to a new directory and do not overwrite previous runs.

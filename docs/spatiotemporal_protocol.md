# Causal spatiotemporal reconstruction

## Research question

Can two-hour historical context improve reconstruction in a fixed geographical
observation gap beyond the existing calibrated trend-residual estimator?

This is a causal **current-time reconstruction** experiment, not a prediction of
future observations. Current sparse measurements are available to the innovation
and fusion models. Persistence is a past-only comparator evaluated at the same
query coordinates.

## Protocol

Reuse the existing multiscale regional split (750 km exclusion, seed 42,
500/3,500 observations, up to 1,000 targets). The previous context is the
immediately preceding available two-hour epoch with the same region and budget.
Both contexts exclude that region. Start each date without history; skip
missing or non-consecutive pairs. All models use the same eligible current cases.
The historical budget is additional information, not a cost-matched comparison
with a single snapshot. The static baseline must therefore be evaluated again
on exactly these cases.

For current observations x,y and queries q, let P be the previous epoch's
trend-residual field evaluated using previous **context only**. Test both
solar-relative persistence and Earth-fixed persistence (rotate the current
solar-relative coordinates by -30 degrees for a 2-hour lookback).

The innovation reconstruction is

    f_temporal(q) = P(q) + S(x, y - P(x), q)

where S is the frozen degree-two spherical trend + residual ordinary Kriging
operator (scale 1,200 km, nugget 0.1). Compare static S(x,y,q), both persistence
fields, both full innovation fields, and a convex blend of static and innovation.
Calibrate the coordinate frame and weight in {0,0.25,0.5,0.75,1} separately per
budget on May 10 only by mean case RMSE; weight zero recovers the spatial model.

Run May 11 development first:

    python -m atlas.spatiotemporal_reconstruction --development-only

Then run the historical cross-date evaluation:

    python -m atlas.spatiotemporal_reconstruction

The four previously analyzed dates are retrospective development checks, not
untouched final-test dates for this new research hypothesis. A new event/date
set and repeated seeds are needed before claiming robust temporal improvement.
Compare condition-specific deterioration as well as mean RMSE. No improvement
is assumed.

Outputs are stored in out/gnss/spatiotemporal_reconstruction; source datasets,
checkpoints and existing benchmark tables are unchanged. Do not update existing
scientific figures or README claims until the actual run succeeds.

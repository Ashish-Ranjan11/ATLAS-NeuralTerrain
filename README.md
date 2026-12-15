# ATLAS

**Multiscale reconstruction of sparsely observed ionospheric and geospatial fields**

ATLAS is an independent scientific computing project investigating how irregular GNSS measurements and sparse spatial observations can be used to reconstruct continuous fields. It compares geostatistical interpolation, neural fields and graph neural networks, with an emphasis on geographical gaps, cross-date generalization and uncertainty.

The strongest practical candidate is a regularized global trend combined with calibrated local residual Kriging. Graph-conditioned fusion is an evaluated extension, not the primary source of the improvement.

![Actual ATLAS reconstruction using 3500 observations on 17 March 2024 at 12 UTC](docs/assets/reconstruction_reference.png)

*Recorded reconstruction from archived Madrigal GNSS-derived observations. The six panels show the selected observations, reconstructed VTEC, empirical interval width, nearest observation distance, expert disagreement and the unsupported-distance mask. White gaps in the interval panel are unavailable estimates, not zero uncertainty.*

## Independent evaluation

| Context budget | Original Kriging | Calibrated Kriging | Trend residual | Graph fusion |
|---:|---:|---:|---:|---:|
| 500 | 3.076967 | 2.845344 | 2.626445 | 2.625678 |
| 3,500 | 2.912963 | 2.694982 | 2.429583 | 2.427752 |

Values are mean region–epoch RMSE in TECU (lower is better), with 83 eligible cases per budget across four held-out dates. Trend residual reduced mean RMSE by **14.64% / 16.59%** relative to original Kriging and **7.69% / 9.85%** relative to calibrated Kriging, for the 500 / 3,500 observation budgets respectively. The incremental improvement from graph fusion was less than 0.1%.

![Independent reconstruction benchmark](docs/assets/independent_rmse.png)

![Cross-date benchmark](docs/assets/cross_date_rmse.png)

Training and calibration used May 10, 2024; May 11 was the development date. Four other GNSS dates (March 17, March 24, October 10 and October 13, 2024) were subsequently evaluated with frozen reconstruction configurations. The study uses contemporaneous context observations, not future forecasting. There were 1,162 model evaluation records and 160,278 query-context records; budgets share target observations, so these counts are not independent measurements.

[Overall metrics](results/gnss/independent_validation/overall_summary.csv) · [Daily](results/gnss/independent_validation/daily_summary.csv) · [Condition](results/gnss/independent_validation/condition_summary.csv) · [Region](results/gnss/independent_validation/regional_summary.csv)

<!-- GENERATED PREVIEW START -->
## Interactive model preview

[Open the preview source](docs/preview/index.html) · [Preview instructions](docs/preview/README.md)

Run `python -m http.server 8000 --directory docs` and open `http://localhost:8000/preview/` for the interactive explorer. GitHub Pages can also serve the `docs/` directory. GitHub’s README itself does not execute JavaScript.

15 actual archived reconstruction snapshots are available in the explorer. Select a scientific layer or replay timestamps within a fixed date, budget, seed and interval level.

![Reconstructed field at 2024-10-10 12:00 UTC · 3,500 observations · seed 42](docs/assets/2024-10-10T12-00_context3500_seed42_level95.png)

### Constellation coverage

![Observed GNSS constellations](docs/assets/2024-03-17T12-00_context3500_seed42_level95_constellations.png)

2024-03-17 12:00 UTC · 3,500 observations · seed 42. Constellation panel uses the full retained source snapshot, not the selected context. Locations are ionospheric pierce points and receiver coordinates, not spacecraft orbits.

<!-- GENERATED PREVIEW END -->

## Scientific method

```mermaid
flowchart TD
    A[Archived GNSS LOS TEC observations] --> B[Quality filtering and pierce point coordinates]
    B --> C[Available context and withheld targets]
    C --> D[Regularized spherical background]
    C --> E[Calibrated local Kriging]
    D --> F[Residual field]
    F --> G[Local residual Kriging]
    G --> H[Trend-residual VTEC estimate]
    D --> H
    E --> I[Optional graph-conditioned fusion]
    H --> I
    C --> J[Observation graph and geometry]
    J --> I
    H --> K[Empirical prediction intervals]
    K --> L[Global map and distance-support diagnostics]
```

For an observation at latitude and longitude, ATLAS uses a unit-sphere coordinate representation with approximate solar-relative longitude `longitude + 15 × UTC hour`. The degree-two spherical polynomial background is ridge-regularized. Its residuals are interpolated using a local ordinary Kriging system with exponential covariance, 16 neighbors, a 1,200 km correlation length, and a calibrated nugget. The predicted field is the sum of global trend and interpolated local residual. The optional graph gate mixes the statistical experts with constrained weights in [0,1].

Earlier research included terrain DEM reconstruction, MLP/SIREN baselines, geographic and solar-relative graph neural fields, geometry-aware expert fusion, real-GNSS transfer and direct training, and receiver/satellite relational ablations. Terrain graph RMSE was 280.58 m versus 321.01 m for Kriging over two alternative regional holdouts on one terrain tile. Direct GNSS training reduced receiver-holdout RMSE by 18.57% relative to the frozen JPL-trained graph; it did not beat IDW. Relational message passing did not consistently improve accuracy. These findings informed the multiscale approach.

![Development multiscale comparison](docs/assets/multiscale_rmse.png)

## Uncertainty and coverage

Empirical error quantiles from May 11 are used to estimate fixed-width and distance-conditioned prediction intervals. At 3,500 observations, the nominal 95% distance-conditioned interval attained 95.09% pooled coverage, but 90.48% during storm-period evaluations and 99.71% during reference periods. The intervals are not formal distribution-free guarantees. An unsupported-distance mask prevents displaying calibrated bounds beyond the observed calibration-distance range.

![Observed uncertainty coverage](docs/assets/uncertainty_coverage.png)

![Validation coverage](docs/assets/validation_coverage.png)

East Asia has only three eligible region–epoch cases on the four evaluation dates, compared with 48 in North America and 32 in Europe. The global grids are exploratory reconstructions, not globally validated products. Context-adaptive uncertainty and physics-aware experiments have implementation plans/code; no unverified performance is reported here. Spatiotemporal modeling is a proposed extension.

## Scientific data

| Source | Use |
|---|---|
| [Copernicus DEM](https://dataspace.copernicus.eu/) | Terrain elevation |
| [JPL IONEX](https://sideshow.jpl.nasa.gov/pub/iono_daily/) | Historical gridded VTEC maps |
| [IGS](https://igs.org/) | Station-inspired sampling |
| [MIT Haystack Madrigal](https://cedar.openmadrigal.org/) | Archived GNSS receiver and line-of-sight TEC products |

Madrigal instrument 8000, kindat 3505: retained observations use a 350 km thin shell, 30–90° elevation and two-hour snapshots. These are derived GNSS observations, not raw RF signals or independently measured electron density. The six historical daily datasets are March 17/24, May 10/11 and October 10/13, 2024. Preserve the original data-provider citation and follow data redistribution requirements. Raw HDF5 archives, full point-level prediction outputs and checkpoints are deliberately excluded from Git.

## Reproduce locally

Python 3.11 is the development environment. Install the project's existing requirements and preview dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install plotly streamlit
```

With the original processed datasets and saved checkpoints in `out/gnss/`, run the relevant modules in the project. The following commands use the descriptive filenames adopted during refactoring:

```bash
python -m atlas.multiscale_reconstruction
python -m atlas.coverage_aware_fusion
python -m atlas.independent_validation
python -m atlas.predictive_uncertainty
python -m atlas.global_reconstruction --date 2024-03-17 --hour 12 --context 3500
python scripts/build_research_preview.py
python -m http.server 8000 --directory docs
```

The generator consumes existing results without training or changing checkpoints. The optional research dashboard (`apps/research_dashboard.py`, when present) can also be run using `python -m streamlit run apps/research_dashboard.py`. The published summary CSVs are sufficient to reproduce the benchmark figures; rerunning all models requires the scientific inputs and training artifacts. Some included fallback summaries were transcribed from printed logs at their displayed precision; the preview generator replaces these with local original CSV files when available.

## Repository organization

- `atlas/` — scientific ingestion, models, benchmarking, uncertainty and reconstruction modules.
- `apps/` — local interactive research dashboard, if present.
- `results/` — compact benchmark summaries and evaluation records, with raw data excluded.
- `docs/assets/` — actual reconstruction images and data-derived figures.
- `docs/preview/` — browser-based scientific preview.
- `scripts/build_research_preview.py` — preview and curated result export; does not modify Git history.
- `tests/` — existing validation tests.

## Limitations

This is an experimental research prototype, not an operational space-weather monitoring or GNSS correction service. Historical snapshot replay is not live data ingestion. Satellite constellation maps identify observed satellite IDs, receiver positions and ionospheric pierce points; they do not depict spacecraft orbital locations. Geographical validation is uneven, uncertainty changes with geomagnetic conditions, and the results do not establish universal superiority or scientific novelty. Further independent dates, stronger external baselines and reproducibility checks are needed before publication.

**Ashish Ranjan** · Computer Science and Engineering · Sikkim Manipal Institute of Technology

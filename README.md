<div align="center">

# ATLAS

### Graph-Conditioned Neural Fields for Sparse Geospatial and Ionospheric Reconstruction

Scientific Machine Learning · Graph Neural Networks · Geospatial Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Domain](https://img.shields.io/badge/Domain-Geospatial%20AI-219653)
![Status](https://img.shields.io/badge/Research-In%20Progress-orange)

</div>

## Overview

ATLAS is an experimental scientific machine learning framework
for reconstructing incomplete geospatial fields from sparse
and irregularly distributed observations.

The project investigates two reconstruction domains:

- Terrain elevation reconstruction using satellite-derived
  digital elevation models.
- Global ionospheric Vertical Total Electron Content (VTEC)
  reconstruction using historical scientific maps and
  GNSS-derived observations.

ATLAS explores the integration of graph neural networks,
continuous neural representations and observation-aware
expert fusion under limited spatial coverage.

## Research Objectives

- Reconstruct missing geographical measurements.
- Learn spatial dependencies through graph message passing.
- Investigate adaptive fusion of local and global predictors.
- Evaluate generalization across unseen geographical regions
  and historical ionospheric conditions.
- Investigate robustness during extreme space weather.
- Extend reconstruction to real GNSS observation networks.

## Architecture

```mermaid
flowchart TD
    A[Scientific Data Sources] --> B[Preprocessing]
    B --> C[Sparse Observation Sampling]
    C --> D[Spatial Graph Construction]
    C --> E[Continuous Neural Field]
    D --> F[Graph Neural Encoder]
    F --> G[Local Prediction]
    E --> H[Global Prediction]
    G --> I[Coverage-Adaptive Fusion]
    H --> I
    I --> J[Reconstructed Geospatial Field]
    J --> K[Scientific Evaluation]
```

### Graph Neural Encoder

A GraphSAGE-style message-passing architecture learns
relationships between geographically neighboring observations.

The graph branch combines inverse-distance interpolation
with a learned residual correction.

### Continuous Neural Field

A coordinate-conditioned neural network combines smooth
MLP representations with sinusoidal components to model
continuous spatial variations.

### Adaptive Fusion

A trainable weighting mechanism combines graph and neural
field predictions according to observation coverage.

    Prediction = alpha * Graph + (1 - alpha) * Field

A second architectural variant investigates geometry-aware
fusion using neighborhood distances, directional coverage,
local variability and expert disagreement.

### Solar-Relative Representation

For ionospheric modeling, ATLAS investigates an approximate
solar-relative longitude transformation:

    Solar Longitude = Longitude + 15 * UTC Hour

This representation helps align observations with the
daily solar cycle.

## Scientific Datasets

| Dataset | Application | Status |
|---|---|---|
| Copernicus DEM | Terrain elevation | Acquired |
| NASA JPL IONEX | Global VTEC reconstruction | Acquired |
| IGS station catalogue | Station-inspired sampling | Acquired |
| Madrigal receiver catalogue | Historical receiver geometry | Acquired |
| Madrigal LOS TEC | Observation-level reconstruction | Acquisition in progress |

### Data Sources

- [Copernicus Data Space](https://dataspace.copernicus.eu/)
- [NASA JPL Ionospheric Products](https://sideshow.jpl.nasa.gov/pub/iono_daily/)
- [International GNSS Service](https://igs.org/)
- [MIT Haystack Madrigal](https://cedar.openmadrigal.org/)

Large scientific datasets are not distributed with this repository.

## Experimental Methodology

ATLAS evaluates reconstruction using:

- Random observation holdouts.
- Contiguous geographical region holdouts.
- Station-inspired observation sampling.
- Cross-date ionospheric reconstruction.
- Geomagnetic storm-period evaluation.
- Architectural ablation studies.

Evaluation metrics include MAE, RMSE and R-squared.

## Preliminary Results

### Terrain: Regional Reconstruction

Mean RMSE across two alternative regional holdouts.

| Model | RMSE (m) |
|---|---:|
| Graph Neural Network | **280.58** |
| Fixed Fusion | 288.88 |
| Local Kriging | 321.01 |
| IDW | 321.40 |
| Adaptive Fusion | 333.14 |
| Neural Field | 370.08 |
| MLP | 387.60 |
| SIREN | 523.73 |

The graph model achieved a 27.6% lower mean regional RMSE
than the MLP baseline in this preliminary experiment.

These results are based on a single terrain dataset and
two regional holdout configurations.

### Multi-Day Ionospheric Reconstruction

The cross-date experiment contains:

- 40 historical training maps.
- 16 withheld-date evaluation maps.
- 11 model configurations.
- Three observation sampling strategies.
- 528 completed model evaluations.

The evaluation includes May 10-11, 2024,
during the May geomagnetic storm period.

Mean RMSE across sixteen evaluation maps:

| Model | Random | Regional | Station-inspired |
|---|---:|---:|---:|
| IDW | 1.250 | 16.971 | 7.082 |
| Local Kriging | **0.649** | 16.657 | 6.099 |
| MLP per map | 3.265 | **12.965** | **5.518** |
| Geographic Graph | 2.219 | 18.537 | 6.789 |
| Geographic Adaptive | 2.678 | 17.975 | 6.642 |
| Solar Graph | 1.825 | 19.432 | 6.743 |
| Solar Fixed | 4.484 | 15.664 | 6.853 |
| Solar Adaptive | 2.117 | 15.315 | 6.205 |

All VTEC errors are measured in TECU.

Solar-relative coordinates reduced regional RMSE by
approximately 14.8% compared with geographic adaptive fusion.

Classical interpolation and per-map neural fitting remain
stronger baselines in several evaluation settings.

## Installation

```bash
git clone https://github.com/Ashish-Ranjan11/ATLAS-NeuralTerrain.git
cd ATLAS-NeuralTerrain

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Running Experiments

Acquire and preprocess the relevant scientific datasets
before running the benchmarks.

### Classical and Neural Baselines

```bash
python -m atlas.benchmark --domain all --epochs 300
```

### Graph and Hybrid Architectures

```bash
python -m atlas.hybrid --domain all --steps 300 --variant all
```

### Regional Robustness

```bash
python -m atlas.robustness --domain all --seed 123
```

### Multi-Day VTEC Reconstruction

```bash
python -m atlas.acquire_multiday

python -m atlas.crossdate --steps 600 --mlp-epochs 300
```

## Technology Stack

| Category | Technologies |
|---|---|
| Deep Learning | PyTorch |
| Scientific Computing | NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Geospatial Processing | Rasterio |
| Scientific Data | IONEX, HDF5, h5py |
| Data Engineering | Pandas, MadrigalWeb |
| Visualization | Matplotlib |
| Infrastructure | Google Colab, GitHub |

## Research Limitations

- Terrain evaluation currently covers a limited geographical area.
- Existing VTEC experiments reconstruct JPL reference maps.
- Station-inspired sampling is not equivalent to independently
  processed GNSS measurements.
- Neural and classical models use different fitting strategies.
- Adaptive fusion has not consistently outperformed all baselines.
- Independent validation and uncertainty calibration remain pending.
- Scientific novelty has not yet been established.

## Research Roadmap

- [x] Scientific data acquisition and preprocessing
- [x] Classical interpolation benchmarks
- [x] MLP and SIREN baselines
- [x] Custom spatial graph neural network
- [x] Coverage-adaptive neural fusion
- [x] Regional robustness experiments
- [x] Cross-date VTEC reconstruction
- [x] Solar-relative coordinate evaluation
- [ ] Validate geometry-aware expert fusion
- [ ] Real GNSS observation processing
- [ ] Hierarchical receiver-pierce-point graphs
- [ ] Physics-aware modeling
- [ ] Uncertainty quantification
- [ ] Independent scientific validation
- [ ] Interactive scientific visualization
- [ ] Research manuscript

## Author

**Ashish Ranjan**

Undergraduate Researcher | Computer Science and Engineering

Sikkim Manipal Institute of Technology

[GitHub](https://github.com/Ashish-Ranjan11)

---

ATLAS is an ongoing independent research project.
All reported results are preliminary experimental findings.


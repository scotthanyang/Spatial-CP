# Spatial Conformal Inference through Localized Quantile Regression

[![arXiv](https://img.shields.io/badge/arXiv-2412.01098-b31b1b.svg)](https://arxiv.org/abs/2412.01098)
[![ICML 2026](https://img.shields.io/badge/ICML-2026-4b44ce.svg)](https://icml.cc/virtual/2026/poster/64211)

This repository contains the Python experiment code for **Localized Spatial Conformal Prediction (LSCP)** from the paper *Spatial Conformal Inference through Localized Quantile Regression* by Hanyang Jiang and Yao Xie.

LSCP constructs spatially adaptive prediction intervals by learning conditional quantiles of prediction residuals from neighboring calibration locations. The implementation uses quantile random forests and compares LSCP with four conformal-prediction baselines.

The current repository snapshot covers the three synthetic scenarios and the New Mexico and Georgia mobile-network experiments reported in arXiv v2. It is research code rather than a packaged LSCP library.

## Methods

| Method | Implementation in this repository |
| --- | --- |
| **LSCP** | Learns lower and upper residual quantiles from neighboring calibration residuals using a quantile random forest. |
| **EnbPI** | Uses empirical residual quantiles from a spatial neighborhood. |
| **GSCP** | Uses global empirical residual quantiles across the calibration set. |
| **SLSCP** | Uses distance-weighted local residual quantiles with a Gaussian kernel. |
| **LCP** | Uses feature-distance-weighted residual quantiles over the calibration set. |

All five methods are evaluated at a nominal coverage level of 90% in the committed drivers.

## Paper-to-code map

The result numbering below follows [arXiv:2412.01098v2](https://arxiv.org/abs/2412.01098v2).

| Paper result | Experiment | Driver | Shared implementation |
| --- | --- | --- | --- |
| Table 2; Figures 3(a–f) and 4 | Three synthetic spatial scenarios | [`synthetic_LSCP.py`](synthetic_LSCP.py) | [`utils.py`](utils.py) |
| Table 3; Figures 3(g–j) | New Mexico and Georgia mobile-network data | [`real_data.py`](real_data.py) | [`utils.py`](utils.py) |
| Theoretical results in Section 4 | Coverage analysis under stationarity and spatial mixing | No numerical driver | Not applicable |

The ICML 2026 project description also discusses agriculture and housing-price applications. Code and data for those experiments are not included in this snapshot.

## Repository organization

```text
.
|-- README.md
|-- requirements.txt
|-- synthetic_LSCP.py       # Synthetic scenarios and all five methods
|-- real_data.py            # New Mexico and Georgia experiments
|-- utils.py                # Simulation, quantile, bandwidth, and plotting helpers
|-- real_data/
|   |-- README.md            # Data provenance and schema notes
|   |-- weight_NM.csv        # Processed New Mexico observations
|   `-- weight_GA.csv        # Processed Georgia observations
`-- data/                    # Generated synthetic cache (created at runtime)
```

## Installation

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/scotthanyang/Spatial-CP.git
cd Spatial-CP
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Or in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository is tested with Python 3.11.

## Running the experiments

Run commands from the repository root. Each driver prints average interval width and empirical coverage for LSCP and the four baselines, then displays the corresponding spatial heatmaps or violin plots.

### Synthetic experiments

Run one of the three scenarios:

```bash
python synthetic_LSCP.py --scenario 1
python synthetic_LSCP.py --scenario 2
python synthetic_LSCP.py --scenario 3
```

The committed defaults are:

| Option | Default | Meaning |
| --- | ---: | --- |
| `--scenario` | `1` | Synthetic response scenario; choose `1`, `2`, or `3`. |
| `--n-data` | `12000` | Number of randomly sampled observations. |
| `--grid-size` | `100` | Number of intervals along each axis; the plotted grid has `101 × 101` points. |
| `--seed` | `40` | NumPy random seed. |
| `--data-dir` | `data/` | Cache for generated training, calibration, test, and grid CSVs. |

Synthetic data are generated on the first run and reused when all four cache files matching the scenario, sample size, grid size, and seed already exist. To check the pipeline with a smaller development run:

```bash
python synthetic_LSCP.py --scenario 1 --n-data 500 --grid-size 10
```

> **Memory note.** The published default constructs a dense Gaussian-process covariance over 22,201 sample and grid locations. One float64 covariance matrix alone is approximately 3.67 GiB, before additional arrays and factorization workspace. Use a machine with sufficient memory, or begin with the smaller command above.

### Real-data experiments

The processed datasets are included. Select the state on the command line:

```bash
python real_data.py --state NM
python real_data.py --state GA
```

New Mexico remains the default when `--state` is omitted. For a faster development check, subsample either dataset without changing the full-data default:

```bash
python real_data.py --state NM --max-rows 1000
```

A custom processed CSV can be supplied with `--data-file`; it must contain `X` and `Y` coordinate columns and either an `average_score` or legacy `averge_score` target column. The `--max-rows` option requires at least 400 rows because the baseline configuration uses 151-neighbor queries.

Use `python synthetic_LSCP.py --help` or `python real_data.py --help` to view all options.

## Experiment details

### Synthetic driver

`synthetic_LSCP.py`:

1. generates spatial covariates and noise from Matérn Gaussian processes;
2. forms the selected response scenario;
3. splits the observations into training, calibration, and test sets;
4. fits a five-nearest-neighbor point predictor;
5. constructs 90% prediction intervals with LSCP, EnbPI, GSCP, SLSCP, and LCP;
6. reports aggregate coverage and width; and
7. visualizes interval width and grid-level coverage/width distributions.

### Real-data driver

`real_data.py` uses a 40%/40%/20% training/calibration/test split. It fits a nearest-neighbor point predictor, evaluates the same five interval methods, and summarizes coverage and width over spatial subregions.

## Data

The two processed CSV files contain mobile-network measurements derived from the [Speedtest by Ookla Global Fixed and Mobile Network Performance Maps](https://registry.opendata.aws/speedtest-global-performance/):

| File | Region | Rows | Target column in the committed file |
| --- | --- | ---: | --- |
| [`real_data/weight_NM.csv`](real_data/weight_NM.csv) | New Mexico | 24,983 | `average_score` |
| [`real_data/weight_GA.csv`](real_data/weight_GA.csv) | Georgia | 28,587 | `averge_score` (legacy spelling) |

Ookla distributes the source dataset under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [`real_data/README.md`](real_data/README.md) for provenance and limitations.

## Reproduction status

### Reproducibility note

The polished drivers give each quantile forest an explicit `random_state` derived from `--seed`. The original repository snapshot relied on NumPy's remaining global RNG state, so its LSCP result could change depending on whether synthetic data were generated or loaded from cache. Generated and cached runs are now identical for the same settings, but LSCP numbers may differ from an earlier unseeded run of the original snapshot.

| Component | Status |
| --- | --- |
| Synthetic scenarios 1–3 | Included in one configurable driver. |
| New Mexico and Georgia experiments | Included with processed data. |
| LSCP, EnbPI, GSCP, SLSCP, and LCP comparisons | Included in both drivers. |
| Deterministic train/calibration/test splits | Included through fixed seeds. |
| Synthetic cache-directory creation | Included. |
| Raw Ookla download and preprocessing pipeline | Not included. |
| Agriculture and housing experiments mentioned by the ICML 2026 page | Not included. |
| Saved publication-ready figures and result tables | Not included; the drivers print metrics and display plots interactively. |
| Reusable package/API | Not included; this is experiment-oriented research code. |

## Citation

If you use this repository, please cite the accompanying paper:

```bibtex
@inproceedings{jiang2026spatial,
  title     = {Spatial Conformal Inference through Localized Quantile Regression},
  author    = {Jiang, Hanyang and Xie, Yao},
  booktitle = {International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=PwAMkd4xan}
}
```

Paper links: [ICML 2026](https://icml.cc/virtual/2026/poster/64211) · [arXiv](https://arxiv.org/abs/2412.01098)

## License

No software license has been declared for the code in this repository. The included Ookla-derived data remains subject to the source dataset's [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

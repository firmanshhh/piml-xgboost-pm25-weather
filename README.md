# PIML XGBoost PM2.5 Weather

Physics-informed machine learning pipeline for PM2.5 concentration modeling with XGBoost and meteorological observations.

This repository contains a reproducible Python workflow for preprocessing air-quality and automatic weather station data, training an XGBoost model, evaluating PM2.5 predictions, and exporting publication-ready figures and metrics.

## Highlights

- End-to-end PM2.5 modeling pipeline using XGBoost.
- Physics-informed feature engineering for meteorology, ventilation, humidity, precipitation, and time-series behavior.
- Optional physics-style monotonic constraint modes.
- Time-aware train, validation, and test split.
- Model comparison between meteorology-only predictors and combined meteorology plus PM2.5 history features.
- Exported metrics, residual diagnostics, prediction plots, Taylor diagram, and concentration-range performance tables.

## Recommended Repository Name

Use this GitHub repository name:

```text
piml-xgboost-pm25-weather
```

It is short, searchable, and accurately describes the project: physics-informed machine learning, XGBoost, PM2.5, and weather predictors.

Other good alternatives:

- `physics-informed-xgboost-pm25`
- `pm25-weather-xgboost-pipeline`
- `piml-pm25-forecasting`

## Project Layout

```text
.
|-- data/
|   |-- raw/              # Local source data; not committed by default
|   `-- processed/        # Generated model-ready input tables
|-- docs/                 # Additional project notes
|-- models/               # Trained model artifacts
|-- outputs/              # Generated figures, tables, and metrics
|-- scripts/              # Command-line entry points
|-- src/
|   `-- piml_pm25/        # Python package source code
|-- environment.yml       # Conda environment specification
|-- requirements.txt      # Pip dependency list
`-- README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Or use Conda:

```powershell
conda env create -f environment.yml
conda activate piml-xgboost-pm25
```

## Data

Raw and processed data files are intentionally ignored by git. Place local input files in:

```text
data/raw/
```

The preprocessing step creates the model-ready file:

```text
data/processed/Xgboost_INPUT_WMO.csv
```

Current expected raw sources:

- AWS meteorological spreadsheets in `data/raw/AWS/`
- PM2.5 source file in `data/raw/PM25/`

The PM2.5 source file can be `.csv`, `.xlsx`, or `.xls`.

## Run the Pipeline

Run preprocessing, training, evaluation, and plotting end to end:

```powershell
python scripts/run_pipeline.py
```

Run each stage separately:

```powershell
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
python scripts/plot.py
```

Run lightweight model tuning:

```powershell
python scripts/tune.py
```

Compare meteorology-only features against the combined feature set:

```powershell
python scripts/compare_feature_modes.py
```

## Configuration

Main project paths, model settings, feature mode, date range, and XGBoost hyperparameters live in:

```text
src/piml_pm25/config.py
```

Important defaults:

- `feature_mode="combined"`
- `target_transform="log1p"`
- `constraint_mode="none"`
- `use_sample_weights=False`
- simulation period: `2025-12-01` to `2026-03-31`

Set `feature_mode="meteorology"` to evaluate meteorological predictors only. Set `constraint_mode` to `core` or `physics` when constrained behavior is preferred over the best test-set score.

## Outputs

Generated artifacts are written to:

```text
outputs/figures_piml_final/
models/xgb_piml_final.pkl
```

These files are ignored by git because they can be regenerated from the pipeline.

Recent local experiment results showed the combined feature set with `log1p` target transform as the strongest configuration:

```text
RMSE: 7.2518
MAE : 4.8575
R2  : 0.6966
IOA : 0.9070
```

## Notes for GitHub

- Commit source code, scripts, dependency files, and documentation.
- Keep raw datasets, generated processed data, trained `.pkl` models, and output figures outside git unless there is explicit permission to publish them.
- If the data must be shared, prefer a release asset, data repository, institutional storage link, or Git LFS with clear licensing.


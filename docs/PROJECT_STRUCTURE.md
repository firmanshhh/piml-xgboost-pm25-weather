# Project Structure

This project is organized as a Python package with thin command-line scripts.

```text
.
|-- data/
|   |-- README.md
|   |-- raw/                 # Local source files; ignored by git
|   `-- processed/           # Generated modeling tables; ignored by git
|-- docs/
|   `-- PROJECT_STRUCTURE.md
|-- models/                  # Generated trained model artifacts
|-- outputs/                 # Generated figures, tables, and caches
|-- scripts/
|   |-- _bootstrap.py
|   |-- preprocess.py
|   |-- train.py
|   |-- evaluate.py
|   |-- plot.py
|   |-- tune.py
|   |-- compare_feature_modes.py
|   `-- run_pipeline.py
|-- src/
|   `-- piml_pm25/
|       |-- __init__.py
|       |-- config.py
|       |-- data.py
|       |-- metrics.py
|       |-- model.py
|       |-- pipeline.py
|       |-- plotting.py
|       `-- preprocess.py
|-- environment.yml
|-- requirements.txt
`-- README.md
```

## Entry Points

Run the full workflow:

```powershell
python scripts/run_pipeline.py
```

Run stages independently:

```powershell
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
python scripts/plot.py
```

Run experiments:

```powershell
python scripts/tune.py
python scripts/compare_feature_modes.py
```

## Source Modules

```text
src/piml_pm25/config.py      # Project paths, model settings, and feature configuration
src/piml_pm25/preprocess.py  # Raw AWS and PM2.5 sources to processed modeling table
src/piml_pm25/data.py        # Data loading helpers
src/piml_pm25/model.py       # Model-facing API wrappers
src/piml_pm25/metrics.py     # Evaluation-facing API wrappers
src/piml_pm25/plotting.py    # Plotting-facing API wrappers
src/piml_pm25/pipeline.py    # Core pipeline implementation
```

## Git Tracking Policy

Tracked:

- Source code under `src/`
- Runnable scripts under `scripts/`
- Documentation under `README.md`, `docs/`, and `data/README.md`
- Dependency specifications
- Directory placeholders such as `.gitkeep`

Ignored:

- Virtual environments
- Python cache directories
- Raw and processed data files
- Trained model artifacts
- Generated plots, metrics, and cache files

This keeps the GitHub repository lightweight and avoids publishing data or generated artifacts unintentionally.


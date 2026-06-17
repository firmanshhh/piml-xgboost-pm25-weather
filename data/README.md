# Data Layout

The pipeline expects local raw data and generated processed data in this directory. Data files are ignored by git by default so the repository can be published without exposing source datasets.

## Expected Folders

```text
data/
|-- raw/
|   |-- AWS/       # Automatic weather station spreadsheets
|   `-- PM25/      # PM2.5 source file
`-- processed/     # Generated model-ready CSV files
```

## Raw Inputs

The PM2.5 source file can be one of:

```text
.csv
.xlsx
.xls
```

AWS predictors currently mapped by preprocessing:

```text
rr         -> Precip
tt_air_avg -> Tave
tt_air_max -> Tmax
tt_air_min -> Tmin
rh_avg     -> RH
ws_avg     -> WindSpeedAvg
ws_max     -> WindSpeedMax
wd_avg     -> WindDirSin, WindDirCos
pp_air     -> Pressure
sr_avg     -> SolarRadAvg
sr_max     -> SolarRadMax
ev_pan     -> EvapPan
```

AWS `_flag` columns and station metadata are not used as model predictors.

## Processed Input

Build the model-ready file with:

```powershell
python scripts/preprocess.py
```

The generated file is:

```text
data/processed/Xgboost_INPUT_WMO.csv
```

Training also auto-builds this file if it is missing.

## Texture Feature Note

The current raw sources do not include a GLCM texture file. During preprocessing, `glcm_contrast` is filled with `0.0` and later removed before training when it has zero variance.


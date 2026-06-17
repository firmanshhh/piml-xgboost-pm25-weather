"""Build model-ready input data from raw PM2.5 and AWS files."""

from pathlib import Path
import logging

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT


logger = logging.getLogger(__name__)

RAW_PM25_DIR = PROJECT_ROOT / "data" / "raw" / "PM25"
RAW_PM25_PATH = RAW_PM25_DIR / "PM25.csv"
RAW_AWS_DIR = PROJECT_ROOT / "data" / "raw" / "AWS"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "Xgboost_INPUT_WMO.csv"
AWS_PARAMETER_MAP = {
    "rr": "Precip",
    "tt_air_max": "Tmax",
    "tt_air_avg": "Tave",
    "tt_air_min": "Tmin",
    "rh_avg": "RH",
    "ws_avg": "WindSpeedAvg",
    "ws_max": "WindSpeedMax",
    "wd_avg": "WindDir",
    "pp_air": "Pressure",
    "sr_avg": "SolarRadAvg",
    "sr_max": "SolarRadMax",
    "ev_pan": "EvapPan",
}
AWS_NUMERIC_COLUMNS = list(AWS_PARAMETER_MAP)


def _to_number(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        series = series.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(series, errors="coerce")


def _wind_direction_components(direction_degrees: pd.Series) -> pd.DataFrame:
    radians = np.deg2rad(direction_degrees)
    return pd.DataFrame({
        "WindDirSin": np.sin(radians),
        "WindDirCos": np.cos(radians),
    }, index=direction_degrees.index)


def resolve_pm25_path(path: Path = RAW_PM25_PATH) -> Path:
    path = Path(path)
    if path.exists():
        return path

    candidates = sorted(RAW_PM25_DIR.glob("PM25.*")) or sorted(RAW_PM25_DIR.glob("*"))
    candidates = [p for p in candidates if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    if not candidates:
        raise FileNotFoundError(f"No PM2.5 raw file found in {RAW_PM25_DIR}")
    return candidates[0]


def load_pm25(path: Path = RAW_PM25_PATH) -> pd.DataFrame:
    path = resolve_pm25_path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported PM2.5 file format: {path}")

    if "Time" not in df.columns or "Conc (ug/m3)" not in df.columns:
        raise ValueError(f"PM2.5 file must contain Time and Conc (ug/m3): {path}")

    out = pd.DataFrame({
        "Time": pd.to_datetime(df["Time"], errors="coerce"),
        "Conc (ug/m3)": _to_number(df["Conc (ug/m3)"]),
    })
    out = out.dropna(subset=["Time", "Conc (ug/m3)"])
    out = out.sort_values("Time").drop_duplicates("Time", keep="last")
    return out


def load_aws_files(raw_dir: Path = RAW_AWS_DIR, timezone: str = "Asia/Jakarta") -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No AWS .xlsx files found in {raw_dir}")

    frames = []
    usecols = ["Tanggal"] + AWS_NUMERIC_COLUMNS
    for path in files:
        df = pd.read_excel(path, sheet_name="Worksheet", usecols=usecols, engine="openpyxl")
        frames.append(df)

    aws = pd.concat(frames, ignore_index=True)
    aws["Time"] = (
        pd.to_datetime(aws["Tanggal"], errors="coerce", utc=True)
        .dt.tz_convert(timezone)
        .dt.tz_localize(None)
    )

    for col in AWS_NUMERIC_COLUMNS:
        aws[col] = _to_number(aws[col])

    aws = aws.dropna(subset=["Time"]).sort_values("Time")
    return aws


def aggregate_aws_hourly(aws: pd.DataFrame) -> pd.DataFrame:
    wind_components = _wind_direction_components(aws["wd_avg"])
    aws = pd.concat([aws, wind_components], axis=1)

    indexed = aws.set_index("Time")
    hourly = indexed.resample("h").agg({
        "tt_air_avg": "mean",
        "tt_air_max": "max",
        "tt_air_min": "min",
        "rh_avg": "mean",
        "rr": "sum",
        "ws_avg": "mean",
        "ws_max": "max",
        "WindDirSin": "mean",
        "WindDirCos": "mean",
        "pp_air": "mean",
        "sr_avg": "mean",
        "sr_max": "max",
        "ev_pan": "sum",
    })
    hourly = hourly.rename(columns={
        **AWS_PARAMETER_MAP,
        "WindDirSin": "WindDirSin",
        "WindDirCos": "WindDirCos",
    })
    hourly = hourly.reset_index()

    # Proxy for short-term cooling/stability because vertical profile data is not
    # available in the current raw sources.
    hourly["Delta_T"] = hourly["Tave"].shift(1) - hourly["Tave"]
    hourly["Delta_T"] = hourly["Delta_T"].fillna(0)

    return hourly


def build_processed_dataset(
    pm25_path: Path = RAW_PM25_PATH,
    aws_dir: Path = RAW_AWS_DIR,
    output_path: Path = PROCESSED_PATH,
    timezone: str = "Asia/Jakarta",
) -> pd.DataFrame:
    pm25 = load_pm25(pm25_path)
    aws = aggregate_aws_hourly(load_aws_files(aws_dir, timezone=timezone))

    data = pm25.merge(aws, on="Time", how="inner")

    required = [
        "Time",
        "Tave",
        "Tmax",
        "Tmin",
        "RH",
        "Delta_T",
        "Precip",
        "WindSpeedAvg",
        "WindSpeedMax",
        "WindDirSin",
        "WindDirCos",
        "Pressure",
        "SolarRadAvg",
        "SolarRadMax",
        "EvapPan",
        "Conc (ug/m3)",
    ]
    data = data[required].copy()

    data["glcm_contrast"] = 0.0
    logger.warning(
        "Raw GLCM texture data was not found; glcm_contrast is filled with 0.0. "
        "Add a raw GLCM source before using this feature scientifically."
    )

    feature_cols = [c for c in data.columns if c != "Time"]
    data[feature_cols] = data[feature_cols].replace([np.inf, -np.inf], np.nan)
    data[feature_cols] = data[feature_cols].interpolate(limit_direction="both")
    data = data.dropna(subset=feature_cols)
    data = data.sort_values("Time").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    logger.info("Processed dataset saved to %s with shape %s", output_path, data.shape)
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    build_processed_dataset()

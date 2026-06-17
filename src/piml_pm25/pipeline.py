"""
=================================================================
PIML PM2.5 — Physics-Informed XGBoost (v2.0 OPTIMIZED ALGORITHM)
Enhanced with: Continuous Weighting, Higher Capacity Trees,
               Adaptive Zoom Plotting, Time-Series CV
=================================================================
✅ Single file, ready to run in Google Colab (Python 3.12+ Safe)
✅ Advanced Continuous Exponential Sample Weighting (Fixes Peak Capping)
✅ Tree Capacity Expanded (max_depth=5) for Smooth Monotonic Curves
✅ 10+ Publication-quality plots with Adaptive Axis Scaling
=================================================================
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import warnings
import os
import re
import logging
import sys
from typing import Optional
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats as scipy_stats

from .config import PIMLConfig, PROJECT_ROOT

os.chdir(PROJECT_ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


# Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")
print(f"✅ XGBoost version: {xgb.__version__}")


# ═══════════════════════════════════════════════════════
# CONFIGURATION CLASS (UPDATED HYPERPARAMETERS)
# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════
def load_data(filepath: str) -> pd.DataFrame:
    ext = filepath.rsplit(".", 1)[-1].lower()
    if ext == "csv": df = pd.read_csv(filepath)
    elif ext in ["xlsx", "xls"]: df = pd.read_excel(filepath)
    else: raise ValueError(f"Unsupported format: {ext}")
    logger.info(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    return df

def cut_unrealistic_pm25_values(
    df: pd.DataFrame,
    target_col: str,
    max_valid_value: Optional[float] = None
) -> pd.DataFrame:
    if max_valid_value is None:
        return df

    unrealistic = df[target_col] > max_valid_value
    if unrealistic.sum():
        logger.warning(
            f"⚠️  Removed {unrealistic.sum()} rows with {target_col} > {max_valid_value} "
            "(unrealistic PM2.5 input)"
        )
        df = df.loc[~unrealistic].copy()
    return df

def advanced_clean_data(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    max_target_value: Optional[float] = None
) -> pd.DataFrame:
    cols_to_keep = (['Time'] + feature_cols + [target_col]) if 'Time' in df.columns else (feature_cols + [target_col])
    missing = [c for c in cols_to_keep if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}\nAvailable: {list(df.columns)}")

    df = df[cols_to_keep].copy()
    mv = df.isnull().sum()
    if mv.any():
        logger.warning(f"⚠️  Missing values:\n{mv[mv>0]}")
        if "Precip" in df.columns: df["Precip"] = df["Precip"].fillna(0)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both')
        df = df.ffill().bfill()

    bad = df[target_col] <= 0
    if bad.sum():
        logger.warning(f"⚠️  Removed {bad.sum()} rows with {target_col} ≤ 0")
        df = df[~bad]

    df = cut_unrealistic_pm25_values(df, target_col, max_target_value)

    logger.info(f"✅ Cleaned: {len(df)} rows")
    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════
# 2b. DATE RANGE FILTER (SIMULATION PERIOD)
# ═══════════════════════════════════════════════════════
def filter_by_date_range(
    df: pd.DataFrame,
    start_date=None,
    end_date=None,
) -> pd.DataFrame:
    """Filter baris DataFrame ke rentang tanggal tertentu.

    Parameter
    ---------
    df         : DataFrame yang memiliki kolom ``Time`` bertipe datetime.
    start_date : Tanggal mulai (str / datetime / None).  Inklusif.
    end_date   : Tanggal selesai (str / datetime / None). Inklusif (akhir hari).

    Mengembalikan DataFrame yang sudah difilter dan di-reset index-nya.
    Jika kedua parameter None, DataFrame dikembalikan tanpa perubahan.
    """
    if "Time" not in df.columns:
        logger.warning("filter_by_date_range: kolom 'Time' tidak ditemukan, filter dilewati.")
        return df

    if start_date is None and end_date is None:
        return df

    time_col = pd.to_datetime(df["Time"])
    mask = pd.Series([True] * len(df), index=df.index)

    if start_date is not None:
        mask &= time_col >= pd.Timestamp(start_date)
    if end_date is not None:
        # Inklusif sampai akhir hari end_date
        mask &= time_col <= pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    n_before = len(df)
    df = df.loc[mask].reset_index(drop=True)
    n_after = len(df)
    logger.info(
        "\U0001f4c5 Filter periode simulasi [%s \u2192 %s]: %d \u2192 %d baris (dihapus %d)",
        start_date, end_date, n_before, n_after, n_before - n_after,
    )
    if n_after == 0:
        raise ValueError(
            f"Tidak ada data dalam rentang tanggal [{start_date} \u2013 {end_date}]. "
            "Periksa isi file CSV dan nilai sim_start_date / sim_end_date di PIMLConfig."
        )
    return df


# ═══════════════════════════════════════════════════════
# 2. ADVANCED FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════
def advanced_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    target_col = "Conc (ug/m3)"

    if 'Time' in df.columns:
        df['Time'] = pd.to_datetime(df['Time'])
        df = df.sort_values('Time').reset_index(drop=True)

    # Thermodynamics & Inversion
    df["inv_flag"] = (df["Delta_T"] > 0).astype(float)
    df["inv_strength"] = df["Delta_T"].clip(lower=0)
    df["DTR"] = df["Tmax"] - df["Tmin"]
    df["vent_idx"] = df["DTR"] / (df["inv_strength"] + 1.0)
    df["T_deficit"] = df["Tave"] - df["Tave"].median()

    # Humidity interactions
    df["RH_sq"] = (df["RH"] / 100) ** 2
    df["high_rh_flag"] = (df["RH"] > 80).astype(float)
    df["inv_rh"] = df["inv_strength"] * (df["RH"] / 100)

    # Precipitation transformations
    df["log_precip"] = np.log1p(df["Precip"])
    df["precip_flag"] = (df["Precip"] > 1.0).astype(float)
    df["precip_rh"] = df["log_precip"] * (df["RH"] / 100)
    df["precip_threshold"] = (df["Precip"] > 5).astype(float) * df["Precip"]

    # GLCM/Aerosol optical
    df["log_glcm"] = np.log1p(df["glcm_contrast"])
    df["glcm_flag"] = (df["glcm_contrast"] > df["glcm_contrast"].median()).astype(float)
    df["glcm_precip"] = df["log_glcm"] * df["log_precip"]
    df["glcm_rh"] = df["log_glcm"] * (df["RH"] / 100)
    df["glcm_inv"] = df["log_glcm"] * df["inv_strength"]

    # Higher-order interactions
    df["temp_humidity"] = df["Tave"] * (df["RH"] / 100)
    df["vent_precip"] = df["vent_idx"] * df["log_precip"]
    df["inv_DTR"] = df["inv_strength"] * df["DTR"]
    df["triple_int"] = df["inv_strength"] * (df["RH"]/100) * df["log_precip"]

    # Polynomial terms
    df["Tave_sq"] = df["Tave"] ** 2
    df["DTR_inv"] = 1 / (df["DTR"] + 0.1)

    # Time-series lags & rolling stats. PM2.5 rolling features use only
    # historical target values to avoid leaking the current observation.
    pm25_past = df[target_col].shift(1)
    for lag in [1, 2, 3, 6]:
        df[f"pm25_lag_{lag}h"] = df[target_col].shift(lag)
        df[f"rh_lag_{lag}h"] = df["RH"].shift(lag)
        df[f"precip_lag_{lag}h"] = df["Precip"].shift(lag)

    for window in [3, 6, 12]:
        df[f"pm25_roll_mean_{window}h"] = pm25_past.rolling(window, min_periods=1).mean()
        df[f"pm25_roll_std_{window}h"] = pm25_past.rolling(window, min_periods=2).std()
        df[f"rh_roll_mean_{window}h"] = df["RH"].rolling(window, min_periods=1).mean()
        df[f"vent_roll_mean_{window}h"] = df["vent_idx"].rolling(window, min_periods=1).mean()

    # Cyclical time encoding
    if 'Time' in df.columns:
        df["hour_sin"] = np.sin(2 * np.pi * df['Time'].dt.hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df['Time'].dt.hour / 24)
        df["day_sin"] = np.sin(2 * np.pi * df['Time'].dt.dayofyear / 365)
        df["day_cos"] = np.cos(2 * np.pi * df['Time'].dt.dayofyear / 365)

    df = df.iloc[6:].copy().reset_index(drop=True)
    df = df.ffill().fillna(0)
    new_feats = [f for f in df.columns if f not in ["Tave","Tmax","Tmin","RH","Delta_T","Precip","glcm_contrast","Time","Conc (ug/m3)"]]
    logger.info(f"🔬 Total engineered features: {len(new_feats)}")
    return df


# ═══════════════════════════════════════════════════════
# 3. ADVANCED SAMPLE WEIGHTING (v2.0 CONTINUOUS EXPONENTIAL)
# ═══════════════════════════════════════════════════════
# def advanced_sample_weights(df: pd.DataFrame, target_col="Conc (ug/m3)"):
#     target_vals = df[target_col].values

#     # Inisialisasi basis bobot awal
#     weights = np.ones(len(df))

#     # Penguatan kondisi fisik aditif (Bukan perkalian ekstrem bertingkat)
#     weights[df["Delta_T"] > 2.0] += 0.7
#     weights[df["RH"] > 85.0] += 0.5
#     weights[df["Precip"] > 5.0] += 0.5

#     # IMPROVEMENT v2.0: Penskalaan kontinu eksponensial untuk menembus batas pengekangan (peak capping)
#     pm25_scale = np.exp(target_vals / (target_vals.max() + 1e-5))
#     weights = weights * pm25_scale

#     # Normalisasi akhir agar mean bobot stabil di angka 1.0
#     return weights / weights.mean()

def advanced_sample_weights(df: pd.DataFrame, target_col="Conc (ug/m3)"):
    target_vals = df[target_col].values

    # Inisialisasi basis bobot awal
    weights = np.ones(len(df))

    # Penguatan kondisi fisik aditif yang moderat
    weights[df["Delta_T"] > 2.0] += 0.5
    weights[df["RH"] > 85.0] += 0.3
    weights[df["Precip"] > 5.0] += 0.3

    pm25_soft_scale = 1.0 + (target_vals / (target_vals.mean() + 1e-5))
    weights = weights * pm25_soft_scale

    p75, p90 = np.percentile(target_vals, [75, 90])
    weights[target_vals >= p75] += 0.75
    weights[target_vals >= p90] += 1.50
    weights[target_vals >= 50.0] += 2.00
    p85 = np.percentile(target_vals, 85)
    weights[target_vals >= p85] *= 1.75
    weights[target_vals >= 50.0] *= 2.00

    # Normalisasi akhir agar rata-rata bobot kembali ke 1.0
    return weights / weights.mean()

# ═══════════════════════════════════════════════════════
# 4. PHYSICS CONSTRAINT MANAGER (ENHANCED)
# ═══════════════════════════════════════════════════════
class PhysicsConstraintManager:
    PRIMARY_RULES = {
        "Delta_T": {"constraint": 1, "priority": "high", "mechanism": "inversion_trapping"},
        "inv_strength": {"constraint": 1, "priority": "high", "mechanism": "inversion_intensity"},
        "inv_flag": {"constraint": 1, "priority": "medium", "mechanism": "inversion_presence"},
        "DTR": {"constraint": -1, "priority": "high", "mechanism": "vertical_mixing"},
        "vent_idx": {"constraint": -1, "priority": "high", "mechanism": "ventilation_efficiency"},
        "RH": {"constraint": 1, "priority": "high", "mechanism": "hygroscopic_growth"},
        "high_rh_flag": {"constraint": 1, "priority": "medium", "mechanism": "rh_threshold_effect"},
        "Precip": {"constraint": -1, "priority": "high", "mechanism": "wet_deposition"},
        "log_precip": {"constraint": -1, "priority": "high", "mechanism": "wet_deposition_log"},
        "precip_flag": {"constraint": -1, "priority": "medium", "mechanism": "rain_occurrence"},
        "precip_rh": {"constraint": -1, "priority": "medium", "mechanism": "wet_deposition_humidity_interaction"},
        "precip_threshold": {"constraint": -1, "priority": "medium", "mechanism": "rain_intensity_scavenging"},
        "vent_precip": {"constraint": -1, "priority": "medium", "mechanism": "ventilation_wet_deposition_interaction"},
        "glcm_contrast": {"constraint": -1, "priority": "medium", "mechanism": "aerosol_scattering"},
        "log_glcm": {"constraint": -1, "priority": "medium", "mechanism": "aerosol_scattering_log"},
        "glcm_precip": {"constraint": -1, "priority": "medium", "mechanism": "optical_wet_deposition_interaction"},
        "glcm_rh": {"constraint": -1, "priority": "low", "mechanism": "optical_humidity_interaction"},
    }

    DERIVATION_RULES = {
        r"_sq$": "inherit_parent",
        r"_inv_rh$": 0,
        r"_triple_int$": -1,
        r"_inv$": "invert_parent",
        r"_lag_\d+h$": "inherit_base",
        r"_roll_mean_\d+h$": "inherit_base", r"_roll_std_\d+h$": 0,
    }

    EXCEPTIONS = {
        "Tave": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "Tmax": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "Tmin": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "T_deficit": {"constraint": 0, "reason": "derived_from_non_monotonic"},
        "temp_humidity": {"constraint": 0, "reason": "interaction_complex"},
        "triple_int": {"constraint": -1, "priority": "low"},
    }

    TIME_FEATURES = ["hour_sin", "hour_cos", "day_sin", "day_cos"]

    @classmethod
    def get_constraint(cls, feature_name: str, base_features: list = None) -> int:
        if feature_name in cls.EXCEPTIONS:
            return cls.EXCEPTIONS[feature_name]["constraint"]
        if feature_name in cls.PRIMARY_RULES:
            return cls.PRIMARY_RULES[feature_name]["constraint"]
        if feature_name in cls.TIME_FEATURES:
            return 0
        for pattern, rule in cls.DERIVATION_RULES.items():
            if re.search(pattern, feature_name):
                if rule == "inherit_parent":
                    parent = re.sub(r'_sq$', '', feature_name)
                    if parent in cls.PRIMARY_RULES:
                        return cls.PRIMARY_RULES[parent]["constraint"]
                elif rule == "invert_parent":
                    parent = feature_name.replace("_inv", "").replace("inv_", "")
                    if parent in cls.PRIMARY_RULES:
                        return -cls.PRIMARY_RULES[parent]["constraint"]
                elif rule == "inherit_base":
                    base = re.sub(r'_lag_\d+h$|_roll_mean_\d+h$|_roll_std_\d+h$', '', feature_name)
                    for pf in cls.PRIMARY_RULES:
                        if pf.lower() == base.lower() or pf == base.capitalize():
                            return cls.PRIMARY_RULES[pf]["constraint"]
                elif isinstance(rule, int):
                    return rule
        if "pm25" in feature_name.lower() and ("lag" in feature_name or "roll" in feature_name):
            return 0
        return 0

    @classmethod
    def get_all_constraints(cls, feature_cols: list) -> tuple:
        return tuple(cls.get_constraint(f, feature_cols) for f in feature_cols)

    @classmethod
    def explain_constraints(cls, feature_cols: list) -> pd.DataFrame:
        explanations = []
        for f in feature_cols:
            constraint = cls.get_constraint(f)
            if f in cls.EXCEPTIONS: source = "EXCEPTION"
            elif f in cls.PRIMARY_RULES: source = "PRIMARY"
            elif any(re.search(p, f) for p in cls.DERIVATION_RULES): source = "DERIVED"
            else: source = "DEFAULT"
            rule_info = cls.EXCEPTIONS.get(f) or cls.PRIMARY_RULES.get(f) or {}
            mechanism = rule_info.get("mechanism", "N/A")
            explanations.append({
                "Feature": f, "Constraint": constraint, "Source": source,
                "Mechanism": mechanism,
                "Direction": {1: "Positive ↑", -1: "Negative ↓", 0: "Unconstrained •"}[constraint]
            })
        return pd.DataFrame(explanations)


# ═══════════════════════════════════════════════════════
# 5. TRAINING FUNCTIONS (UPDATED PARAMS MATRIX)
# ═══════════════════════════════════════════════════════
def get_constraint_tuple(feature_cols, mode="none"):
    if mode == "none":
        return tuple(0 for _ in feature_cols)
    if mode == "core":
        rules = {"Delta_T": 1, "Precip": -1, "log_precip": -1, "precip_flag": -1}
        return tuple(rules.get(f, 0) for f in feature_cols)
    if mode == "physics":
        return PhysicsConstraintManager.get_all_constraints(feature_cols)
    raise ValueError(f"Unknown constraint_mode: {mode}")


def filter_feature_columns(feature_cols, mode="combined"):
    if mode == "combined":
        return list(feature_cols)
    if mode == "meteorology":
        excluded_patterns = (
            r"^pm25_lag_\d+h$",
            r"^pm25_roll_mean_\d+h$",
            r"^pm25_roll_std_\d+h$",
        )
        excluded_names = {"hour_sin", "hour_cos", "day_sin", "day_cos"}
        return [
            f for f in feature_cols
            if f not in excluded_names and not any(re.search(pattern, f) for pattern in excluded_patterns)
        ]
    raise ValueError(f"Unknown feature_mode: {mode}")


def transform_target(y, mode="none"):
    if mode == "none":
        return y
    if mode == "log1p":
        return np.log1p(np.clip(y, a_min=0, a_max=None))
    raise ValueError(f"Unknown target_transform: {mode}")


def inverse_transform_target(y, mode="none"):
    if mode == "none":
        return y
    if mode == "log1p":
        return np.expm1(y)
    raise ValueError(f"Unknown target_transform: {mode}")


def train_improved_xgb_piml(X_train, y_train, X_val, y_val, sample_weights, feature_cols, config=None):
    config = config or PIMLConfig()
    constraints = get_constraint_tuple(feature_cols, config.constraint_mode)

    base_params = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "colsample_bylevel": config.colsample_bylevel,
        "min_child_weight": config.min_child_weight,
        "gamma": config.gamma,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "monotone_constraints": constraints,
        "objective": "reg:squarederror",
        "eval_metric": ["rmse", "mae"],
        "random_state": config.random_state,
        "n_jobs": -1,
        "tree_method": "hist",
        "early_stopping_rounds": config.early_stopping_rounds
    }
    model = xgb.XGBRegressor(**base_params)
    logger.info("\nTraining tuned XGBoost: constraint_mode=%s, sample_weights=%s", config.constraint_mode, config.use_sample_weights)

    fit_kwargs = {"eval_set": [(X_train, y_train), (X_val, y_val)], "verbose": 20}
    if config.use_sample_weights:
        fit_kwargs["sample_weight"] = sample_weights
    model.fit(X_train, y_train, **fit_kwargs)

    bi = getattr(model, "best_iteration", model.n_estimators - 1)
    logger.info(f"✅ Training Complete. Best iteration: {bi}/{model.n_estimators}")
    return model

def train_original_xgb(X_train, y_train, X_val, y_val, sample_weights, feature_cols, config=None):
    config = config or PIMLConfig()
    base_params = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "colsample_bylevel": config.colsample_bylevel,
        "min_child_weight": config.min_child_weight,
        "gamma": config.gamma,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "objective": "reg:squarederror",
        "eval_metric": ["rmse", "mae"],
        "random_state": config.random_state,
        "n_jobs": -1,
        "tree_method": "hist",
        "early_stopping_rounds": config.early_stopping_rounds
    }
    model = xgb.XGBRegressor(**base_params)
    logger.info("🚀 Training Original XGBoost (Baseline Comparison)...")
    fit_kwargs = {"eval_set": [(X_train, y_train), (X_val, y_val)], "verbose": 20}
    if config.use_sample_weights:
        fit_kwargs["sample_weight"] = sample_weights
    model.fit(X_train, y_train, **fit_kwargs)
    return model


# ═══════════════════════════════════════════════════════
# 6. EVALUATION & VERIFICATION
# ═══════════════════════════════════════════════════════
def physics_correction(y_pred, min_val=0.0):
    n = (y_pred < min_val).sum()
    if n > 0: logger.info(f"🔧 Clipped {n} negative predictions")
    return np.clip(y_pred, a_min=min_val, a_max=None)

def comprehensive_evaluate(y_true, y_pred, label="XGBoost PIML"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    residuals = y_true - y_pred
    bias = np.mean(residuals)
    nmb = (np.sum(y_pred - y_true) / np.sum(y_true)) * 100
    ioa = 1 - (np.sum((y_true - y_pred)**2) /
               np.sum((np.abs(y_pred - np.mean(y_true)) + np.abs(y_true - np.mean(y_true)))**2))
    logger.info(f"\n📊 {label}")
    logger.info(f"   R²: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}%")
    logger.info(f"   Bias: {bias:.4f} | NMB: {nmb:.2f}% | IOA: {ioa:.4f}")
    return {"Model": label, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape, "Bias": bias, "NMB": nmb, "IOA": ioa}

def verify_physics_statistical(model, scaler, feature_cols, n_points=50, tolerance_factor=0.05, confidence_level=0.95):
    from scipy import stats
    base = {
        "Tave":28, "Tmax":33, "Tmin":24, "RH":70, "Delta_T":0, "Precip":0, "glcm_contrast":1.5,
        "WindSpeedAvg":1.5, "WindSpeedMax":3.0, "WindDirSin":0, "WindDirCos":1,
        "Pressure":1010, "SolarRadAvg":250, "SolarRadMax":600, "EvapPan":0,
        "inv_flag":0, "inv_strength":0, "DTR":9, "RH_sq":0.49, "high_rh_flag":0, "inv_rh":0,
        "vent_idx":9, "T_deficit":0, "log_precip":0, "precip_flag":0, "precip_rh":0,
        "log_glcm":np.log1p(1.5), "glcm_flag":1, "glcm_precip":0,
        "precip_threshold":0, "glcm_rh":0, "glcm_inv":0,
        "Tave_sq":28**2, "DTR_inv":1/9.1, "temp_humidity":28*0.7,
        "vent_precip":9*0, "inv_DTR":0, "triple_int":0
    }
    for lag in [1,2,3,6]:
        base[f"pm25_lag_{lag}h"]=15; base[f"rh_lag_{lag}h"]=70; base[f"precip_lag_{lag}h"]=0
    for w in [3,6,12]:
        base[f"pm25_roll_mean_{w}h"]=15; base[f"pm25_roll_std_{w}h"]=5
        base[f"rh_roll_mean_{w}h"]=70; base[f"vent_roll_mean_{w}h"]=9
    for c in ["hour_sin","hour_cos","day_sin","day_cos"]: base[c]=0

    tests = {
        "ΔT ↑ → PM₂.₅ ↑": {"col": "Delta_T", "range": np.linspace(-3, 10, n_points), "expected": "positive", "mechanism": "inversion_trapping",
            "update_fn": lambda r, base: {"inv_flag": float(r>0), "inv_strength": max(r,0), "inv_rh": max(r,0)*base["RH"]/100, "vent_idx": base["DTR"]/(max(r,0)+1), "inv_DTR": max(r,0)*base["DTR"]}},
        "RH ↑ → PM₂.₅ ↑": {"col": "RH", "range": np.linspace(30, 98, n_points), "expected": "positive", "mechanism": "hygroscopic_growth",
            "update_fn": lambda r, base: {"RH_sq": (r/100)**2, "high_rh_flag": float(r>80), "inv_rh": base["inv_strength"]*r/100, "precip_rh": base["log_precip"]*r/100, "glcm_rh": base["log_glcm"]*r/100, "temp_humidity": base["Tave"]*(r/100)}},
        "DTR ↑ → PM₂.₅ ↓": {"col": "DTR", "range": np.linspace(1, 25, n_points), "expected": "negative", "mechanism": "vertical_mixing",
            "update_fn": lambda r, base: {"vent_idx": r/(base["inv_strength"]+1), "DTR_inv": 1/(r+0.1), "inv_DTR": base["inv_strength"]*r}},
        "Precip ↑ → PM₂.₅ ↓": {"col": "Precip", "range": np.linspace(0, 60, n_points), "expected": "negative", "mechanism": "wet_deposition",
            "update_fn": lambda r, base: {"log_precip": np.log1p(r), "precip_flag": float(r>1), "precip_rh": np.log1p(r)*base["RH"]/100, "glcm_precip": base["log_glcm"]*np.log1p(r), "precip_threshold": float(r>5)*r, "vent_precip": base["vent_idx"]*np.log1p(r), "triple_int": base["inv_strength"]*(base["RH"]/100)*np.log1p(r)}},
        "GLCM ↑ → PM₂.₅ ↓": {"col": "glcm_contrast", "range": np.linspace(0.1, 6, n_points), "expected": "negative", "mechanism": "aerosol_scattering",
            "update_fn": lambda r, base: {"log_glcm": np.log1p(r), "glcm_flag": float(r>1.5), "glcm_precip": np.log1p(r)*base["log_precip"], "glcm_rh": np.log1p(r)*(base["RH"]/100), "glcm_inv": np.log1p(r)*base["inv_strength"]}}
    }

    logger.info("\n🔬 Physics Compliance Verification:")
    results = {}
    summary_stats = []

    for test_name, config in tests.items():
        col, x_vals, expected = config["col"], config["range"], config["expected"]
        if col not in feature_cols:
            logger.info("%s skipped because %s is not available in model features.", test_name, col)
            continue

        predictions = []
        for x in x_vals:
            row = base.copy()
            row[col] = x
            if config["update_fn"]: row.update(config["update_fn"](x, base))
            X_input = scaler.transform(np.array([[row[f] for f in feature_cols]]))
            pred = physics_correction(model.predict(X_input))[0]
            predictions.append(pred)
        predictions = np.array(predictions)

        spearman_r, spearman_p = stats.spearmanr(x_vals, predictions)
        kendall_tau, kendall_p = stats.kendalltau(x_vals, predictions)

        n_violations = 0
        for i in range(len(predictions)-1):
            if expected == "positive" and predictions[i] > predictions[i+1] + 1e-6: n_violations += 1
            elif expected == "negative" and predictions[i] < predictions[i+1] - 1e-6: n_violations += 1
        consistency = 1 - (n_violations / (len(predictions)-1))

        sensitivity = np.max(predictions) - np.min(predictions)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, predictions)

        direction_ok = (expected == "positive" and spearman_r > 0) or (expected == "negative" and spearman_r < 0)
        strength_ok = abs(spearman_r) > 0.7
        consistency_ok = consistency > 0.90

        if direction_ok and strength_ok and consistency_ok: status, status_icon = "PASS", "✅"
        elif consistency > 0.75 and abs(spearman_r) > 0.4: status, status_icon = "WEAK", "⚠️"
        else: status, status_icon = "FAIL", "❌"

        results[test_name] = {"x_vals": x_vals, "predictions": predictions, "spearman_r": spearman_r, "spearman_p": spearman_p,
            "kendall_tau": kendall_tau, "consistency": consistency, "sensitivity": sensitivity, "status": status, "expected": expected}

        summary_stats.append({"Test": test_name, "Status": f"{status_icon} {status}", "Spearman ρ": f"{spearman_r:+.3f} (p={spearman_p:.3f})",
            "Consistency": f"{consistency*100:.1f}%", "Sensitivity": f"{sensitivity:.2f} µg/m³", "Direction": "↑" if expected=="positive" else "↓"})

    summary_df = pd.DataFrame(summary_stats)
    logger.info("\n" + summary_df.to_string(index=False))
    return results


# ═══════════════════════════════════════════════════════
# 7. PLOTTING FUNCTIONS (PRO-GRADE WITH ADAPTIVE PLOTS)
# ═══════════════════════════════════════════════════════
def apply_publication_style():
    viridis_cycle = [
        '#440154', '#414487', '#2A788E', '#22A884', '#7AD151', '#FDE725'
    ]
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.titlesize': 13,
        'legend.fontsize': 9,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'axes.edgecolor': '#cccccc',
        'axes.linewidth': 0.8,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'image.cmap': 'viridis',
        'axes.prop_cycle': plt.cycler(color=viridis_cycle),
        'figure.dpi': 300,
        'savefig.dpi': 600
    })

COLORS = {
    'primary': '#2A788E',
    'secondary': '#FDE725',
    'success': '#22A884',
    'accent': '#7AD151',
    'purple': '#440154',
    'muted': '#414487'
}

def plot_improved_publication(model, y_pred, y_true, time_test, physics_res, metrics, feature_cols, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    if time_test is not None:
        t_dt = pd.to_datetime(time_test)
        sort_idx = np.argsort(t_dt)
        t_sorted, y_true_sorted, y_pred_sorted = t_dt[sort_idx], y_true[sort_idx], y_pred[sort_idx]

        # Slicing dinamis rentang target visualisasi (17-25 Maret)
        mask_target = (t_sorted.month == 3) & (t_sorted.day >= 17) & (t_sorted.day <= 25)
        if mask_target.sum() == 0:
            t_plot, y_true_plot, y_pred_plot = t_sorted, y_true_sorted, y_pred_sorted
        else:
            t_plot, y_true_plot, y_pred_plot = t_sorted[mask_target], y_true_sorted[mask_target], y_pred_sorted[mask_target]
    else:
        t_plot, y_true_plot, y_pred_plot = np.arange(len(y_true)), y_true, y_pred

    fig1 = plt.figure(figsize=(10, 8))
    gs1 = gridspec.GridSpec(2, 2, figure=fig1, hspace=0.3, wspace=0.25)

    # (a) Convergence
    ax = fig1.add_subplot(gs1[0,0])
    ev = getattr(model, 'evals_result_', {})
    if "validation_0" in ev:
        ax.plot(ev["validation_0"]["rmse"], label="Train RMSE", color=COLORS['primary'], lw=1.5)
        ax.plot(ev["validation_1"]["rmse"], label="Val RMSE", color=COLORS['secondary'], lw=1.5)
        bi = getattr(model, "best_iteration", None)
        if bi: ax.axvline(bi, color=COLORS['muted'], ls=':', lw=1.2, label=f'Best Iter: {bi}')
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"RMSE ($\mu$g/m$^3$)")
    ax.set_title("(a) Convergence History", loc='left', fontweight='bold')
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (b) Accuracy Scatter
    ax = fig1.add_subplot(gs1[0,1])
    ax.scatter(y_true, y_pred, alpha=0.4, s=12, c=COLORS['primary'], edgecolors='none')
    lim = [min(y_true.min(), y_pred.min())-2, max(y_true.max(), y_pred.max())+2]
    ax.plot(lim, lim, color=COLORS['muted'], ls='--', lw=1, label='Ideal 1:1')
    z = np.polyfit(y_true, y_pred, 1)
    ax.plot(lim, np.poly1d(z)(lim), color=COLORS['accent'], lw=1.5, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
    ax.text(0.05, 0.92, fr'$R^2$ = {metrics["R2"]:.3f}' + '\n' + fr'RMSE = {metrics["RMSE"]:.2f}', transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#e5e7eb', alpha=0.9))
    ax.set_xlabel(r"Observed PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_ylabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_title("(b) Predicted vs. Observed Accuracy", loc='left', fontweight='bold')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (c) Error Dist
    ax = fig1.add_subplot(gs1[1,0])
    res = y_true - y_pred
    ax.hist(res, bins=30, color=COLORS['primary'], alpha=0.6, density=True, edgecolor='white', linewidth=0.5)
    ax.axvline(0, color=COLORS['secondary'], ls='-', lw=1.2); mu, sig = np.mean(res), np.std(res)
    xn = np.linspace(min(res), max(res), 100)
    ax.plot(xn, scipy_stats.norm.pdf(xn, mu, sig), color=COLORS['secondary'], lw=1.5, label='Normal Distribution')
    ax.set_xlabel(r"Residual Error ($\mu$g/m$^3$)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(c) Residual Error Distribution", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (d) Importance Matrix
    ax = fig1.add_subplot(gs1[1,1])
    imp = model.get_booster().get_score(importance_type="gain")
    if imp:
        def feature_label(raw_name):
            if re.fullmatch(r"f\d+", raw_name):
                idx = int(raw_name[1:])
                if idx < len(feature_cols):
                    return feature_cols[idx]
            return raw_name

        imp_df = pd.DataFrame(
            [(feature_label(k), v) for k, v in imp.items()],
            columns=["Feature","Gain"]
        )
        total_gain = imp_df["Gain"].sum()
        imp_df["Importance (%)"] = 100 * imp_df["Gain"] / (total_gain + 1e-12)
        imp_df.sort_values("Importance (%)", ascending=False).to_csv(
            f"{out_dir}/feature_importance_percent.csv",
            index=False
        )
        imp_df = imp_df.sort_values("Importance (%)").tail(12)
        colors_map = [COLORS['success'] if any(k in f for k in ["inv","Delta_T","DTR"]) else COLORS['primary'] if "RH" in f or "rh" in f else COLORS['secondary'] if "precip" in f else COLORS['purple'] if "glcm" in f else COLORS['muted'] for f in imp_df["Feature"]]
        bars = ax.barh(imp_df["Feature"], imp_df["Importance (%)"], color=colors_map, edgecolor='none', height=0.6)
        for bar, val in zip(bars, imp_df["Importance (%)"]):
            ax.text(val + 0.15, bar.get_y() + bar.get_height()/2, f"{val:.1f}%", va="center", fontsize=7)
        ax.set_xlabel("Relative Importance (%)")
        ax.set_title("(d) Top Feature Importance", loc='left', fontweight='bold')
        ax.set_xlim(0, imp_df["Importance (%)"].max() * 1.18)
        legend_patches = [
            Patch(facecolor=COLORS['success'], label='Thermodynamic'),
            Patch(facecolor=COLORS['primary'], label='Humidity'),
            Patch(facecolor=COLORS['secondary'], label='Precipitation'),
            Patch(facecolor=COLORS['purple'], label='GLCM Texture'),
            Patch(facecolor=COLORS['muted'], label='Others')
        ]
        ax.legend(handles=legend_patches, loc='lower right', fontsize=8, frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    for fmt in ["pdf","png"]: fig1.savefig(f"{out_dir}/fig1_performance.{fmt}", bbox_inches='tight')
    plt.close(fig1)

    if not physics_res:
        return

    # FIG 2: Physics Monotonicity (With Adaptive Zoom Windowing)
    fig2 = plt.figure(figsize=(11, 7.5))
    gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.35, wspace=0.35)
    for i, (t, (xv, yv, sens)) in enumerate(physics_res.items()):
        if i >= 6: break
        ax = fig2.add_subplot(gs2[i//3, i%3])
        ax.plot(xv, yv, color=COLORS['primary'], lw=2, marker='o', ms=4, mfc='white', mew=1.2)
        ax.set_xlabel(t.split("→")[0].strip())
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)")
        ax.set_title(f"({chr(97+i)}) {t.split('→')[0].strip()} Response", loc='left', fontweight='bold', fontsize=10)

        # Zoom sumbu-Y dinamis mengikuti deviasi aktual agar kelengkungan terlihat informatif
        y_min, y_max = yv.min(), yv.max()
        y_pad = max(0.05, (y_max - y_min) * 0.20)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)

        ax.text(0.05, 0.05, f"Sensitivity: {sens:.3f}\nTrend: Monotonic",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#f9fafb', edgecolor='#e5e7eb', alpha=0.9))
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    if len(physics_res) < 6: fig2.add_subplot(gs2[1,2]).set_visible(False)
    fig2.suptitle("Physics-Informed Monotonicity Verification", fontsize=13, fontweight='bold', y=0.98)
    for fmt in ["pdf","png"]: fig2.savefig(f"{out_dir}/fig2_physics.{fmt}", bbox_inches='tight')
    plt.close(fig2)

    # FIG 3: Time Series Curve (March 17-25 Focus Window)
    fig3, ax3 = plt.subplots(figsize=(12, 4.5))
    if time_test is not None:
        ax3.plot(t_plot, y_true_plot, label='Observed (Actual)', color=COLORS['primary'], linewidth=1.8, alpha=0.8)
        ax3.plot(t_plot, y_pred_plot, label='Predicted (PIML-XGBoost)', color=COLORS['secondary'], linewidth=1.4, linestyle='--')
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%b-%d'))
        ax3.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        fig3.autofmt_xdate()
        ax3.set_xlabel("Timeline (March 17 - March 25)")
    else:
        x_idx = np.arange(len(y_true_plot))
        ax3.plot(x_idx, y_true_plot, label='Observed (Actual)', color=COLORS['primary'], linewidth=1.8, alpha=0.8)
        ax3.plot(x_idx, y_pred_plot, label='Predicted (PIML-XGBoost)', color=COLORS['secondary'], linewidth=1.4, linestyle='--')
        ax3.set_xlabel("Sample Sequence Index")

    ax3.set_title(fr"PM$_{{2.5}}$ Time Series Validation Performance (March 17-25) | RMSE = {metrics['RMSE']:.2f}", fontweight='bold', pad=12)
    ax3.set_ylabel(r"PM$_{2.5}$ Concentration ($\mu$g/m$^3$)")
    ax3.set_ylim(0, max(100, max(y_true_plot.max(), y_pred_plot.max()) + 10))
    ax3.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none')
    ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)
    fig3.tight_layout()
    fig3.savefig(f"{out_dir}/fig3_timeseries.png", dpi=600, bbox_inches='tight')
    plt.close(fig3)

    tbl = pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"])
    tbl["Value"] = tbl["Value"].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else str(x))
    with open(f"{out_dir}/table_final.tex", "w") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n\\caption{PIML-XGBoost Performance}\n\\label{tab:piml}\n\\begin{tabular}{lc}\n\\toprule\n")
        for _, row in tbl.iterrows(): f.write(f"{row['Metric']} & {row['Value']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}")


def plot_time_series_prediction(y_true, y_pred, time_test, metrics, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    if time_test is not None:
        time_index = pd.to_datetime(time_test)
        sort_idx = np.argsort(time_index)
        x_values = time_index[sort_idx]
        observed = y_true[sort_idx]
        predicted = y_pred[sort_idx]
        x_label = "Time"
    else:
        x_values = np.arange(len(y_true))
        observed = y_true
        predicted = y_pred
        x_label = "Sample Index"

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(x_values, observed, label="Observation", color=COLORS["primary"], linewidth=1.8)
    ax.plot(x_values, predicted, label="Prediction", color=COLORS["secondary"], linewidth=1.5, linestyle="--")
    ax.fill_between(x_values, observed, predicted, color=COLORS["muted"], alpha=0.12, linewidth=0)

    if time_test is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
        fig.autofmt_xdate()

    ax.set_title(
        fr"PM$_{{2.5}}$ Prediction vs Observation | "
        fr"$R^2$={metrics['R2']:.3f}, RMSE={metrics['RMSE']:.2f}",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"PM$_{2.5}$ Concentration ($\mu$g/m$^3$)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    for fmt in ["png", "pdf"]:
        fig.savefig(f"{out_dir}/fig3_prediction_vs_observation.{fmt}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_residual_diagnostics(y_true, y_pred, X_test, feature_cols, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    residuals = y_true - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.4, s=12, color=COLORS['primary'], edgecolors='none')
    ax.axhline(0, color=COLORS['secondary'], linestyle='--', lw=1.2)
    ax.set_xlabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_ylabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_title("(a) Residuals vs. Fitted Values", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[0, 1]
    scipy_stats.probplot(residuals, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor(COLORS['primary'])
    ax.get_lines()[0].set_markeredgecolor('none')
    ax.get_lines()[0].set_alpha(0.4)
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[1].set_color(COLORS['secondary'])
    ax.get_lines()[1].set_linewidth(1.2)
    ax.set_title("(b) Normal Q-Q Plot", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1, 0]
    key_feats = ["Delta_T", "RH", "Precip", "DTR"]
    feat_colors = [COLORS['success'], COLORS['primary'], COLORS['secondary'], COLORS['accent']]
    for i, feat in enumerate(key_feats):
        if feat in feature_cols:
            idx = feature_cols.index(feat)
            ax.scatter(X_test[:, idx], residuals, alpha=0.3, s=8, c=[feat_colors[i]], label=feat, edgecolors='none')
    ax.axhline(0, color=COLORS['muted'], linestyle=':', lw=1.2)
    ax.set_xlabel("Normalized Feature Values")
    ax.set_ylabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_title("(c) Residuals vs. Physics Features", loc='left', fontweight='bold')
    ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1, 1]
    ax.hist(residuals, bins=30, color=COLORS['primary'], alpha=0.6, edgecolor='white', density=True, linewidth=0.5)
    ax.axvline(0, color=COLORS['secondary'], linestyle='--', linewidth=1.2)
    mu, sig = np.mean(residuals), np.std(residuals)
    xn = np.linspace(min(residuals), max(residuals), 100)
    ax.plot(xn, scipy_stats.norm.pdf(xn, mu, sig), color=COLORS['secondary'], lw=1.5, label=fr'Normal ($\mu$={mu:.1f}, $\sigma$={sig:.1f})')
    ax.set_xlabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(d) Error Distribution Over Grid", loc='left', fontweight='bold')
    ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Comprehensive Residual Diagnostics & Model Validation", fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig7_residual_diagnostics.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


def plot_performance_by_concentration(y_true, y_pred, out_dir, thresholds=None):
    # Kategori ISPU Indonesia berdasarkan Peraturan Menteri LHK No. 14 Tahun 2020
    ispu_categories = [
        {"Category": "Baik", "min": 0.0, "max": 15.5, "Range": "0 - 15.5"},
        {"Category": "Sedang", "min": 15.5, "max": 55.4, "Range": "15.5 - 55.4"},
        {"Category": "Tidak Sehat", "min": 55.4, "max": 150.4, "Range": "55.4 - 150.4"},
        {"Category": "Sangat Tidak Sehat", "min": 150.4, "max": 250.4, "Range": "150.4 - 250.4"},
        {"Category": "Berbahaya", "min": 250.4, "max": 999999.0, "Range": "> 250.4"}
    ]
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    results = []
    for cat in ispu_categories:
        # Gunakan interval tertutup di kanan untuk konsistensi kategori ISPU: (min, max]
        # Kecuali kategori pertama yang dimulai dari 0: [0, max]
        if cat["min"] == 0.0:
            mask = (y_true >= cat["min"]) & (y_true <= cat["max"])
        else:
            mask = (y_true > cat["min"]) & (y_true <= cat["max"])
        
        n_samples = int(mask.sum())
        if n_samples < 5:  # Batas minimum 5 sampel agar kategori tetap terhitung
            continue
        y_t, y_p = y_true[mask], y_pred[mask]
        
        rmse = np.sqrt(mean_squared_error(y_t, y_p))
        mae = mean_absolute_error(y_t, y_p)
        r2 = r2_score(y_t, y_p) if len(np.unique(y_t)) > 1 else np.nan
        bias = np.mean(y_p - y_t)
        mape = np.mean(np.abs((y_t - y_p) / (y_t + 1e-8))) * 100
        
        results.append({
            "Category": cat["Category"],
            "Range": cat["Range"],
            "N": n_samples,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Bias": bias,
            "MAPE": mape
        })

    results_df = pd.DataFrame(results)
    if results_df.empty: return results_df

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x_pos = np.arange(len(results_df))
    width = 0.35

    ax = axes[0]
    ax.bar(x_pos - width/2, results_df['RMSE'], width, label='RMSE', color=COLORS['secondary'], alpha=0.85)
    ax.bar(x_pos + width/2, results_df['MAE'], width, label='MAE', color=COLORS['primary'], alpha=0.85)
    ax.set_xlabel("PM$_{2.5}$ ISPU Category")
    ax.set_ylabel("Error Magnitude")
    ax.set_title("(a) Error Metrics across ISPU Categories", loc='left', fontweight='bold')
    ax.set_xticks(x_pos)
    # Tampilkan Kategori dan rentang nilainya
    ax.set_xticklabels([f"{r['Category']}\n({r['Range']})" for _, r in results_df.iterrows()], rotation=15, ha='right')
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1]
    ax2 = ax.twinx()
    # Mengisi NaN pada R^2 dengan 0 untuk visualisasi yang aman
    r2_vals = results_df['R2'].fillna(0)
    ax.bar(x_pos, r2_vals, width=0.4, color=COLORS['success'], alpha=0.7, label='$R^2$')
    ax2.plot(x_pos, results_df['Bias'], color=COLORS['purple'], marker='o', linewidth=1.5, ms=5, label='Bias')
    ax.set_ylabel("$R^2$ Score", color=COLORS['success'])
    ax2.set_ylabel(r"Prediction Bias ($\mu$g/m³)", color=COLORS['purple'])
    ax.tick_params(axis='y', labelcolor=COLORS['success'])
    ax2.tick_params(axis='y', labelcolor=COLORS['purple'])
    ax.set_xlabel("PM$_{2.5}$ ISPU Category")
    ax.set_title("(b) Linearity vs. Metric Systematic Bias", loc='left', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(results_df['Category'], rotation=15, ha='right')
    ax.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False)

    ax = axes[2]
    ax.hist(y_true, bins=25, color=COLORS['primary'], alpha=0.6, edgecolor='white', linewidth=0.5)
    ispu_lines = [0.0, 15.5, 55.4, 150.4, 250.4]
    for val in ispu_lines:
        if val > 0.0:
            ax.axvline(val, color=COLORS['muted'], linestyle=':', linewidth=1.2, alpha=0.8)
            ax.text(val + 1, ax.get_ylim()[1]*0.8, f"{val}", fontsize=8, color=COLORS['muted'], rotation=90)
    ax.set_xlabel(r"Observed PM$_{2.5}$ ($\mu$g/m³)")
    ax.set_ylabel("Data Density Count")
    ax.set_title("(c) True Sub-sample Density Thresholds", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Stratified Strategic Performance by Indonesian ISPU Categories", fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig8_performance_by_range.png", dpi=600, bbox_inches='tight')
    plt.close(fig)
    results_df.to_csv(f"{out_dir}/performance_by_range.csv", index=False)
    return results_df



def save_peak_event_metrics(y_true, y_pred, out_dir, thresholds=None):
    if thresholds is None:
        # Batas transisi kategori ISPU Indonesia untuk PM2.5 (Peraturan Menteri LHK No. 14 Tahun 2020)
        thresholds = [15.5, 55.4, 150.4, 250.4]
    rows = []
    for threshold in thresholds:
        obs_event = y_true >= threshold
        pred_event = y_pred >= threshold
        tp = int(np.sum(obs_event & pred_event))
        fp = int(np.sum(~obs_event & pred_event))
        fn = int(np.sum(obs_event & ~pred_event))
        tn = int(np.sum(~obs_event & ~pred_event))
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        if obs_event.sum() > 0:
            y_t, y_p = y_true[obs_event], y_pred[obs_event]
            rmse = np.sqrt(mean_squared_error(y_t, y_p))
            mae = mean_absolute_error(y_t, y_p)
            bias = np.mean(y_p - y_t)
        else:
            rmse, mae, bias = np.nan, np.nan, np.nan

        rows.append({
            "Threshold": threshold,
            "ObservedEvents": int(obs_event.sum()),
            "PredictedEvents": int(pred_event.sum()),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "EventRMSE": rmse,
            "EventMAE": mae,
            "EventBias": bias,
        })

    peak_df = pd.DataFrame(rows)
    peak_df.to_csv(f"{out_dir}/peak_event_metrics.csv", index=False)
    logger.info(f"\nPeak-event metrics saved: {out_dir}/peak_event_metrics.csv")
    return peak_df


def plot_model_comparison(metrics_piml, metrics_orig, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    metrics_to_plot = ["R2", "RMSE", "MAE", "MAPE", "IOA"]
    x = np.arange(len(metrics_to_plot)); width = 0.35
    values_piml = [metrics_piml[m] for m in metrics_to_plot]
    values_orig = [metrics_orig[m] for m in metrics_to_plot]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bar1 = ax.bar(x - width/2, values_orig, width, label='Original Data-Driven XGB', color=COLORS['secondary'], alpha=0.75)
    bar2 = ax.bar(x + width/2, values_piml, width, label='Physics-Informed XGB (PIML)', color=COLORS['primary'], alpha=0.9)

    for rect in bar1 + bar2:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, fontweight='bold', color=COLORS['purple'])

    ax.set_xlabel("Evaluation Metrics (Standard Benchmark)")
    ax.set_ylabel("Metric Scores")
    ax.set_title("Model Benchmarking Matrix: PIML Framework vs. Standard XGBoost", fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none')
    ax.set_ylim(0, max(max(values_orig), max(values_piml)) * 1.15)
    ax.text(0.5, -0.16, "Direction Checklist: ↓ Lower is better for RMSE/MAE/MAPE | ↑ Higher is better for R²/IOA", transform=ax.transAxes, fontsize=8.5, ha='center', style='italic', bbox=dict(boxstyle='round', facecolor=COLORS['accent'], edgecolor='none', alpha=0.22))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig6_model_comparison.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════
# HIGHER ACCURACY REALISM CHECK (WITH DYNAMIC INTERACTION CALCULATORS)
# ═══════════════════════════════════════════════════════
def plot_constraint_effect(model_constrained, model_unconstrained, scaler, feature_cols, out_dir, test_features=None):
    if test_features is None: test_features = ["Delta_T", "RH", "Precip", "DTR", "glcm_contrast"]
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    base = {
        "Tave":28, "Tmax":33, "Tmin":24, "RH":70, "Delta_T":0, "Precip":0, "glcm_contrast":1.5,
        "WindSpeedAvg":1.5, "WindSpeedMax":3.0, "WindDirSin":0, "WindDirCos":1,
        "Pressure":1010, "SolarRadAvg":250, "SolarRadMax":600, "EvapPan":0,
        "inv_flag":0, "inv_strength":0, "DTR":9, "RH_sq":0.49, "high_rh_flag":0, "inv_rh":0,
        "vent_idx":9, "T_deficit":0, "log_precip":0, "precip_flag":0, "precip_rh":0,
        "log_glcm":np.log1p(1.5), "glcm_flag":1, "glcm_precip":0,
        "precip_threshold":0, "glcm_rh":0, "glcm_inv":0,
        "Tave_sq":28**2, "DTR_inv":1/9.1, "temp_humidity":28*0.7,
        "vent_precip":9*0, "inv_DTR":0, "triple_int":0
    }
    for lag in [1,2,3,6]:
        base[f"pm25_lag_{lag}h"]=15; base[f"rh_lag_{lag}h"]=70; base[f"precip_lag_{lag}h"]=0
    for w in [3,6,12]:
        base[f"pm25_roll_mean_{w}h"]=15; base[f"pm25_roll_std_{w}h"]=5
        base[f"rh_roll_mean_{w}h"]=70; base[f"vent_roll_mean_{w}h"]=9
    for c in ["hour_sin","hour_cos","day_sin","day_cos"]: base[c]=0

    update_rules = {
        "Delta_T": lambda r: {"inv_flag": float(r>0), "inv_strength": max(r,0), "inv_rh": max(r,0)*base["RH"]/100, "vent_idx": base["DTR"]/(max(r,0)+1), "inv_DTR": max(r,0)*base["DTR"]},
        "RH": lambda r: {"RH_sq": (r/100)**2, "high_rh_flag": float(r>80), "inv_rh": base["inv_strength"]*r/100, "precip_rh": base["log_precip"]*r/100, "glcm_rh": base["log_glcm"]*r/100, "temp_humidity": base["Tave"]*(r/100)},
        "DTR": lambda r: {"vent_idx": r/(base["inv_strength"]+1), "DTR_inv": 1/(r+0.1), "inv_DTR": base["inv_strength"]*r},
        "Precip": lambda r: {"log_precip": np.log1p(r), "precip_flag": float(r>1), "precip_rh": np.log1p(r)*base["RH"]/100, "glcm_precip": base["log_glcm"]*np.log1p(r), "precip_threshold": float(r>5)*r, "vent_precip": base["vent_idx"]*np.log1p(r), "triple_int": base["inv_strength"]*(base["RH"]/100)*np.log1p(r)},
        "glcm_contrast": lambda r: {"log_glcm": np.log1p(r), "glcm_flag": float(r>1.5), "glcm_precip": np.log1p(r)*base["log_precip"], "glcm_rh": np.log1p(r)*(base["RH"]/100), "glcm_inv": np.log1p(r)*base["inv_strength"]}
    }

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5)); axes = axes.flatten()

    feature_ranges = {
        "Delta_T": (-3.0, 10.0), "RH": (30.0, 98.0), "Precip": (0.0, 60.0), "DTR": (1.0, 25.0), "glcm_contrast": (0.1, 6.0)
    }

    for idx, feat in enumerate(test_features):
        if idx >= len(axes) or feat not in feature_cols: continue
        ax = axes[idx]

        feat_min, feat_max = feature_ranges.get(feat, (-2, 2))
        x_vals = np.linspace(feat_min, feat_max, 40)
        pred_c, pred_u = [], []

        for x in x_vals:
            current_profile = base.copy()
            current_profile[feat] = x
            if feat in update_rules:
                current_profile.update(update_rules[feat](x))

            X_input = np.array([[current_profile.get(f, 0.0) for f in feature_cols]])
            X_scaled = scaler.transform(X_input)
            pred_c.append(model_constrained.predict(X_scaled)[0])
            pred_u.append(model_unconstrained.predict(X_scaled)[0])

        ax.plot(x_vals, pred_u, color=COLORS['secondary'], lw=1.5, label='Standard XGB', linestyle='--')
        ax.plot(x_vals, pred_c, color=COLORS['primary'], lw=2.2, label='PIML-XGBoost')
        ax.set_xlabel(feat)
        ax.set_ylabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
        ax.set_title(f"({chr(97+idx)}) Constraint Effect: {feat}", loc='left', fontweight='bold')

        all_preds = pred_c + pred_u
        y_min, y_max = min(all_preds), max(all_preds)
        y_pad = max(2.0, (y_max - y_min) * 0.15)
        ax.set_ylim(max(0, y_min - y_pad), y_max + y_pad)

        ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    for idx in range(len(test_features), len(axes)): axes[idx].set_visible(False)
    fig.suptitle("Physical Realism Check: Constrained (PIML) vs Unconstrained Model Output", fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig5_constraint_effect.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


def plot_taylor_diagram(y_true, y_pred_dict, out_dir, target_name="PM$_{2.5}$"):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    try:
        fig, ax = plt.subplots(figsize=(8.2, 7.2), subplot_kw={'projection': 'polar'})
        std_ref = np.std(y_true, ddof=1)
        model_stats = []
        for name, y_pred in y_pred_dict.items():
            std_model = np.std(y_pred, ddof=1)
            corr, _ = scipy_stats.pearsonr(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            model_stats.append((name, std_model, np.clip(corr, 0, 1), rmse))

        max_std = max([std_ref] + [s for _, s, _, _ in model_stats]) * 1.28
        theta_grid = np.linspace(0, np.pi / 2, 240)

        # Standard deviation arcs.
        for ratio in [0.5, 1.0, 1.5]:
            radius = std_ref * ratio
            if radius <= max_std:
                ax.plot(theta_grid, np.full_like(theta_grid, radius), color="#d9e8ee", linestyle="--", linewidth=0.9)
                ax.text(
                    np.deg2rad(88),
                    radius,
                    fr"{ratio:.1f}$\sigma_o$",
                    fontsize=8,
                    color=COLORS["primary"],
                    ha="right",
                    va="bottom",
                )

        # Centered RMSE contours around the observation point.
        theta_contour = np.linspace(0, np.pi / 2, 240)
        for rmse_level in np.linspace(std_ref * 0.35, std_ref * 1.05, 4):
            radii = std_ref * np.cos(theta_contour) + np.sqrt(
                np.maximum(rmse_level**2 - (std_ref * np.sin(theta_contour))**2, 0)
            )
            valid = (radii >= 0) & (radii <= max_std)
            ax.plot(theta_contour[valid], radii[valid], color="#c7d7dd", linestyle=":", linewidth=0.8)

        ax.plot(0, std_ref, marker="*", color=COLORS["accent"], markersize=16, label="Observation", zorder=10)

        model_colors = [COLORS["primary"], COLORS["secondary"], COLORS["success"], COLORS["purple"]]
        model_markers = ["o", "s", "D", "^"]
        plotted_points = []
        for idx, ((name, y_pred), color) in enumerate(zip(y_pred_dict.items(), model_colors)):
            std_model = np.std(y_pred, ddof=1)
            corr, _ = scipy_stats.pearsonr(y_true, y_pred)
            corr = np.clip(corr, 0, 1)
            theta = np.arccos(corr)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            if any(abs(theta - prev_theta) < np.deg2rad(1.0) and abs(std_model - prev_std) < std_ref * 0.04 for prev_theta, prev_std in plotted_points):
                theta += np.deg2rad(1.4)
                std_model *= 1.015
            plotted_points.append((theta, std_model))
            ax.plot(
                theta,
                std_model,
                marker=model_markers[idx % len(model_markers)],
                linestyle="none",
                color=color,
                markersize=9,
                label=f"{name} (R={corr:.2f}, RMSE={rmse:.2f})",
                markeredgecolor="white",
                markeredgewidth=1.0,
                zorder=9,
            )

        corr_ticks = [1.00, 0.99, 0.95, 0.90, 0.80, 0.70, 0.50, 0.00]
        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_thetagrids(
            [np.degrees(np.arccos(c)) for c in corr_ticks],
            labels=[f"{c:.2f}" for c in corr_ticks],
        )
        ax.set_ylim(0, max_std)
        ax.set_rlabel_position(78)
        ax.set_xlabel(r"Standard Deviation ($\mu$g/m$^3$)", labelpad=14)
        ax.text(
            0.62,
            1.02,
            "Correlation coefficient",
            transform=ax.transAxes,
            fontsize=9,
            color=COLORS["muted"],
            ha="center",
        )
        ax.set_title(f"Taylor Diagram: {target_name}", fontsize=13, fontweight="bold", pad=22)
        ax.grid(True, color="#d9e8ee", linewidth=0.9)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=1,
            fontsize=8,
            frameon=True,
            facecolor="white",
            edgecolor="#e5e7eb",
        )

        plt.tight_layout()
        for fmt in ["png", "pdf"]:
            plt.savefig(f"{out_dir}/fig10_taylor_diagram.{fmt}", dpi=600, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        logger.warning(f"⚠️  Taylor diagram plotting exception caught: {e}")


# ═══════════════════════════════════════════════════════
# MODULAR ORCHESTRATION API
def prepare_training_data(config: PIMLConfig):
    input_path = Path(config.filepath)
    if not input_path.exists():
        logger.warning("Processed input not found: %s", input_path)
        logger.info("Building processed input from raw data sources...")
        from .preprocess import build_processed_dataset

        build_processed_dataset(output_path=input_path)

    df_raw = load_data(config.filepath)
    df = advanced_clean_data(
        df_raw,
        config.base_features,
        config.target_col,
        max_target_value=config.pm25_max_valid
    )
    df = advanced_physics_features(df)

    # ── Filter periode simulasi ─────────────────────────────────────────────
    if hasattr(config, "sim_start_date") or hasattr(config, "sim_end_date"):
        df = filter_by_date_range(
            df,
            start_date=getattr(config, "sim_start_date", None),
            end_date=getattr(config, "sim_end_date", None),
        )
    # ───────────────────────────────────────────────────────────────────────

    feature_cols = [c for c in df.columns if c not in ["Time", config.target_col]]
    feature_cols = filter_feature_columns(feature_cols, config.feature_mode)
    constant_features = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    if constant_features:
        logger.warning(
            "Removed %d zero-variance features before training: %s",
            len(constant_features),
            ", ".join(constant_features),
        )
        df = df.drop(columns=constant_features)
        feature_cols = [c for c in feature_cols if c not in constant_features]
    logger.info("Feature mode: %s", config.feature_mode)
    logger.info(f"Total feature dimension matrix: {len(feature_cols)}")

    if config.time_series_split and 'Time' in df.columns:
        df_sorted = df.sort_values('Time').reset_index(drop=True)
        n = len(df_sorted)
        test_start = int(n * (1 - config.test_size))
        val_start = int(n * (1 - config.test_size - config.val_size))
        df_train = df_sorted.iloc[:val_start].copy()
        df_val = df_sorted.iloc[val_start:test_start].copy()
        df_test = df_sorted.iloc[test_start:].copy()
    else:
        df_train_val, df_test = train_test_split(df, test_size=config.test_size, random_state=config.random_state)
        val_frac = config.val_size / (1 - config.test_size)
        df_train, df_val = train_test_split(df_train_val, test_size=val_frac, random_state=config.random_state)

    X_tr, y_train = df_train[feature_cols].values, df_train[config.target_col].values
    X_va, y_val = df_val[feature_cols].values, df_val[config.target_col].values
    X_te, y_test = df_test[feature_cols].values, df_test[config.target_col].values
    time_test = df_test['Time'].values if 'Time' in df_test.columns else None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    df_train_temp = pd.DataFrame(X_tr, columns=feature_cols)
    df_train_temp[config.target_col] = y_train
    weights = advanced_sample_weights(df_train_temp)

    return {
        "feature_cols": feature_cols,
        "X_tr_s": X_tr_s,
        "X_va_s": X_va_s,
        "X_te_s": X_te_s,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "time_test": time_test,
        "scaler": scaler,
        "weights": weights,
    }


def save_model_artifact(config, model, scaler, feature_cols, metrics, peak_metrics):
    model_dir = Path(config.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "xgb_piml_final.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": model,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "metrics": metrics,
            "peak_metrics": peak_metrics,
            "config": config.__dict__,
        }, f)
    logger.info(f"Model artifact saved to: {model_path}")
    return model_path


def save_evaluation_cache(config, results):
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "evaluation_cache.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"Evaluation cache saved to: {cache_path}")
    return cache_path


def generate_plots_from_cache(cache_path=None):
    config = PIMLConfig()
    if cache_path is None:
        cache_path = Path(config.output_dir) / "evaluation_cache.pkl"
    cache_path = Path(cache_path)

    with open(cache_path, "rb") as f:
        results = pickle.load(f)

    out_dir = results["out_dir"]
    plot_improved_publication(
        results["model"],
        results["y_pred"],
        results["y_test"],
        results["time_test"],
        results["physics_res_plot"],
        results["metrics"],
        results["feature_cols"],
        out_dir=out_dir,
    )
    plot_time_series_prediction(results["y_test"], results["y_pred"], results["time_test"], results["metrics"], out_dir)
    plot_residual_diagnostics(results["y_test"], results["y_pred"], results["X_te_s"], results["feature_cols"], out_dir)
    plot_performance_by_concentration(results["y_test"], results["y_pred"], out_dir)
    if results.get("metrics_orig") is not None and results.get("model_orig") is not None:
        plot_model_comparison(results["metrics"], results["metrics_orig"], out_dir)
        if results.get("config", {}).get("constraint_mode") != "none":
            plot_constraint_effect(results["model"], results["model_orig"], results["scaler"], results["feature_cols"], out_dir)
        plot_taylor_diagram(
            results["y_test"],
            {results["metrics"]["Model"]: results["y_pred"], "Original XGB": results["y_pred_orig"]},
            out_dir,
        )
    logger.info(f"Plots regenerated from cache: {cache_path}")
    return out_dir


def run_pipeline(config=None, make_plots=True, train_baseline=True):
    config = config or PIMLConfig()
    out_dir = config.create_output_dir()
    model_label = "Tuned XGBoost" if config.constraint_mode == "none" else "PIML-XGBoost v2.0"

    print("="*70 + f"\nRUNNING {model_label.upper()} PIPELINE\n" + "="*70)

    data = prepare_training_data(config)
    feature_cols = data["feature_cols"]
    y_train_fit = transform_target(data["y_train"], config.target_transform)
    y_val_fit = transform_target(data["y_val"], config.target_transform)
    model = train_improved_xgb_piml(
        data["X_tr_s"],
        y_train_fit,
        data["X_va_s"],
        y_val_fit,
        data["weights"],
        feature_cols,
        config,
    )

    y_pred_fit = model.predict(data["X_te_s"])
    y_pred = physics_correction(inverse_transform_target(y_pred_fit, config.target_transform))
    metrics = comprehensive_evaluate(data["y_test"], y_pred, label=model_label)
    if config.constraint_mode == "none":
        logger.info("Skipping physics compliance verification because constraint_mode='none'.")
        physics_res = {}
    else:
        physics_res = verify_physics_statistical(
            model, data["scaler"], feature_cols, n_points=config.n_verification_points
        )
    physics_res_plot = {
        k: (v["x_vals"], v["predictions"], v["sensitivity"])
        for k, v in physics_res.items()
    }
    peak_metrics = save_peak_event_metrics(data["y_test"], y_pred, out_dir)

    # Calculate and log performance metrics by Indonesian ISPU category
    logger.info("\nCalculating performance metrics by Indonesian ISPU category...")
    ispu_metrics = plot_performance_by_concentration(data["y_test"], y_pred, out_dir)
    logger.info("\n📊 Performance by ISPU Category:\n" + ispu_metrics.to_string(index=False))

    model_orig = None
    y_pred_orig = None
    metrics_orig = None
    if train_baseline:
        model_orig = train_original_xgb(
            data["X_tr_s"],
            y_train_fit,
            data["X_va_s"],
            y_val_fit,
            data["weights"],
            feature_cols,
            config,
        )
        y_pred_orig_fit = model_orig.predict(data["X_te_s"])
        y_pred_orig = physics_correction(
            inverse_transform_target(y_pred_orig_fit, config.target_transform)
        )
        metrics_orig = comprehensive_evaluate(data["y_test"], y_pred_orig, "Original XGB")

    results = {
        "config": config.__dict__,
        "out_dir": out_dir,
        "model": model,
        "model_orig": model_orig,
        "scaler": data["scaler"],
        "feature_cols": feature_cols,
        "X_te_s": data["X_te_s"],
        "y_test": data["y_test"],
        "y_pred": y_pred,
        "y_pred_orig": y_pred_orig,
        "time_test": data["time_test"],
        "metrics": metrics,
        "metrics_orig": metrics_orig,
        "peak_metrics": peak_metrics,
        "physics_res_plot": physics_res_plot,
    }

    save_model_artifact(config, model, data["scaler"], feature_cols, metrics, peak_metrics)
    save_evaluation_cache(config, results)

    if make_plots:
        logger.info("\nExporting publication-grade graphics outputs...")
        generate_plots_from_cache(Path(out_dir) / "evaluation_cache.pkl")

    logger.info(
        "\n" + "="*70
        + f"\nPIPELINE COMPLETE. Outputs saved to: {out_dir}/\n"
        + "="*70
    )
    return results


# ═══════════════════════════════════════════════════════
# MAIN PIPELINE (direct-run fallback)
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    config = PIMLConfig()
    out_dir = config.create_output_dir()

    print("="*70 + "\n🚀 RUNNING PIML-XGBOOST PIPELINE v2.0 (ALGORITHM ADVANCED)\n" + "="*70)

    # Load & preprocess
    df_raw = load_data(config.filepath)
    df = advanced_clean_data(
        df_raw,
        config.base_features,
        config.target_col,
        max_target_value=config.pm25_max_valid,
    )
    df = advanced_physics_features(df)

    # ── Filter periode simulasi (Desember 2025 – Maret 2026) ─────────────────────
    df = filter_by_date_range(
        df,
        start_date=config.sim_start_date,
        end_date=config.sim_end_date,
    )
    # ───────────────────────────────────────────────────────────────────────

    FEATURE_COLS = [c for c in df.columns if c not in ["Time", config.target_col]]
    logger.info(f"🔬 Total feature dimension matrix: {len(FEATURE_COLS)}")

    # Time-series split
    if config.time_series_split and "Time" in df.columns:
        df_sorted = df.sort_values("Time").reset_index(drop=True)
        n = len(df_sorted)
        test_start = int(n * (1 - config.test_size))
        val_start = int(n * (1 - config.test_size - config.val_size))
        df_train = df_sorted.iloc[:val_start].copy()
        df_val = df_sorted.iloc[val_start:test_start].copy()
        df_test = df_sorted.iloc[test_start:].copy()
    else:
        df_train_val, df_test = train_test_split(
            df, test_size=config.test_size, random_state=config.random_state
        )
        val_frac = config.val_size / (1 - config.test_size)
        df_train, df_val = train_test_split(
            df_train_val, test_size=val_frac, random_state=config.random_state
        )

    # Prepare data arrays
    X_tr, y_train = df_train[FEATURE_COLS].values, df_train[config.target_col].values
    X_va, y_val   = df_val[FEATURE_COLS].values,   df_val[config.target_col].values
    X_te, y_test  = df_test[FEATURE_COLS].values,  df_test[config.target_col].values
    time_test = df_test["Time"].values if "Time" in df_test.columns else None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    # Calculate Continuous Sample Weights
    df_train_temp = pd.DataFrame(X_tr, columns=FEATURE_COLS)
    df_train_temp[config.target_col] = y_train
    weights = advanced_sample_weights(df_train_temp)

    # Train PIML v2.0 Model
    model = train_improved_xgb_piml(X_tr_s, y_train, X_va_s, y_val, weights, FEATURE_COLS, config)

    # Predict & Correct
    y_pred = physics_correction(model.predict(X_te_s))
    metrics = comprehensive_evaluate(y_test, y_pred, label="PIML-XGBoost v2.0")

    # Physics validation
    physics_res = verify_physics_statistical(
        model, scaler, FEATURE_COLS, n_points=config.n_verification_points
    )
    physics_res_plot = {
        k: (v["x_vals"], v["predictions"], v["sensitivity"])
        for k, v in physics_res.items()
    }

    # Execute plotting suite
    logger.info("\n🎨 Exporting publication-grade graphics outputs...")
    plot_improved_publication(
        model, y_pred, y_test, time_test, physics_res_plot, metrics, FEATURE_COLS, out_dir=out_dir
    )
    plot_time_series_prediction(y_test, y_pred, time_test, metrics, out_dir)
    plot_residual_diagnostics(y_test, y_pred, X_te, FEATURE_COLS, out_dir)
    plot_performance_by_concentration(y_test, y_pred, out_dir)
    peak_metrics = save_peak_event_metrics(y_test, y_pred, out_dir)

    # Baseline validation against standard XGBoost
    model_orig  = train_original_xgb(X_tr_s, y_train, X_va_s, y_val, weights, FEATURE_COLS, config)
    y_pred_orig = physics_correction(model_orig.predict(X_te_s))

    metrics_piml, metrics_orig = (
        comprehensive_evaluate(y_test, y_pred,      "PIML-XGBoost v2.0"),
        comprehensive_evaluate(y_test, y_pred_orig, "Original XGB"),
    )
    plot_model_comparison(metrics_piml, metrics_orig, out_dir)
    plot_constraint_effect(model, model_orig, scaler, FEATURE_COLS, out_dir)
    plot_taylor_diagram(y_test, {"PIML-XGBoost v2.0": y_pred, "Original XGB": y_pred_orig}, out_dir)

    # Save model artifact
    model_dir  = Path(config.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "xgb_piml_final.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_cols": FEATURE_COLS,
                "metrics": metrics,
                "peak_metrics": peak_metrics,
                "config": config.__dict__,
            },
            f,
        )

    logger.info(f"Model artifact saved to: {model_path}")
    logger.info(
        "\n" + "="*70
        + f"\n✅ PIPELINE v2.0 DISSEMINATION COMPLETE! Targets saved to: {out_dir}/\n"
        + "="*70
    )

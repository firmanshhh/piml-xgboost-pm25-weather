"""Run lightweight tuning experiments for the PM2.5 XGBoost models."""

from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from piml_pm25.config import PIMLConfig
from piml_pm25.pipeline import PhysicsConstraintManager, physics_correction, prepare_training_data


def _constraint_tuple(feature_cols, mode):
    if mode == "none":
        return tuple(0 for _ in feature_cols)
    if mode == "core":
        rules = {"Delta_T": 1, "Precip": -1, "log_precip": -1, "precip_flag": -1}
        return tuple(rules.get(f, 0) for f in feature_cols)
    if mode == "physics":
        return PhysicsConstraintManager.get_all_constraints(feature_cols)
    raise ValueError(f"Unknown constraint mode: {mode}")


def _metrics(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    config = PIMLConfig()
    data = prepare_training_data(config)

    candidates = [
        {
            "name": "baseline_current",
            "constraints": "none",
            "sample_weight": True,
            "max_depth": 4,
            "learning_rate": 0.035,
            "n_estimators": 600,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 2,
            "gamma": 0.1,
            "reg_alpha": 0.2,
            "reg_lambda": 1.5,
        },
        {
            "name": "baseline_no_weight",
            "constraints": "none",
            "sample_weight": False,
            "max_depth": 4,
            "learning_rate": 0.035,
            "n_estimators": 600,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 2,
            "gamma": 0.1,
            "reg_alpha": 0.2,
            "reg_lambda": 1.5,
        },
        {
            "name": "core_physics_weighted",
            "constraints": "core",
            "sample_weight": True,
            "max_depth": 4,
            "learning_rate": 0.035,
            "n_estimators": 800,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
        {
            "name": "core_physics_no_weight",
            "constraints": "core",
            "sample_weight": False,
            "max_depth": 4,
            "learning_rate": 0.035,
            "n_estimators": 800,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
        {
            "name": "deeper_no_weight",
            "constraints": "none",
            "sample_weight": False,
            "max_depth": 5,
            "learning_rate": 0.025,
            "n_estimators": 1000,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
        {
            "name": "regularized_no_weight",
            "constraints": "none",
            "sample_weight": False,
            "max_depth": 3,
            "learning_rate": 0.03,
            "n_estimators": 1000,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 4,
            "gamma": 0.2,
            "reg_alpha": 0.3,
            "reg_lambda": 2.0,
        },
        {
            "name": "physics_full_no_weight",
            "constraints": "physics",
            "sample_weight": False,
            "max_depth": 4,
            "learning_rate": 0.035,
            "n_estimators": 800,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
    ]

    rows = []
    for candidate in candidates:
        params = {
            "n_estimators": candidate["n_estimators"],
            "max_depth": candidate["max_depth"],
            "learning_rate": candidate["learning_rate"],
            "subsample": candidate["subsample"],
            "colsample_bytree": candidate["colsample_bytree"],
            "colsample_bylevel": 0.8,
            "min_child_weight": candidate["min_child_weight"],
            "gamma": candidate["gamma"],
            "reg_alpha": candidate["reg_alpha"],
            "reg_lambda": candidate["reg_lambda"],
            "monotone_constraints": _constraint_tuple(data["feature_cols"], candidate["constraints"]),
            "objective": "reg:squarederror",
            "eval_metric": ["rmse", "mae"],
            "random_state": config.random_state,
            "n_jobs": -1,
            "tree_method": "hist",
            "early_stopping_rounds": 30,
        }
        model = xgb.XGBRegressor(**params)
        fit_kwargs = {
            "eval_set": [(data["X_tr_s"], data["y_train"]), (data["X_va_s"], data["y_val"])],
            "verbose": False,
        }
        if candidate["sample_weight"]:
            fit_kwargs["sample_weight"] = data["weights"]
        model.fit(data["X_tr_s"], data["y_train"], **fit_kwargs)
        pred = physics_correction(model.predict(data["X_te_s"]))
        row = {
            **candidate,
            **_metrics(data["y_test"], pred),
            "best_iteration": getattr(model, "best_iteration", None),
        }
        rows.append(row)
        print(f"{row['name']}: R2={row['R2']:.4f}, RMSE={row['RMSE']:.4f}, MAE={row['MAE']:.4f}")

    results = pd.DataFrame(rows).sort_values(["R2", "RMSE"], ascending=[False, True])
    out_path = Path(config.output_dir) / "tuning_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    print("\nTop candidates:")
    print(results[["name", "constraints", "sample_weight", "R2", "RMSE", "MAE", "best_iteration"]].to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

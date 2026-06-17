"""Compare XGBoost performance for meteorology-only and combined predictors."""

from dataclasses import replace
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

import pandas as pd

from piml_pm25.config import PIMLConfig
from piml_pm25.pipeline import (
    comprehensive_evaluate,
    inverse_transform_target,
    physics_correction,
    prepare_training_data,
    train_improved_xgb_piml,
    transform_target,
)


def run_experiment(config: PIMLConfig) -> dict:
    data = prepare_training_data(config)
    y_train_fit = transform_target(data["y_train"], config.target_transform)
    y_val_fit = transform_target(data["y_val"], config.target_transform)

    model = train_improved_xgb_piml(
        data["X_tr_s"],
        y_train_fit,
        data["X_va_s"],
        y_val_fit,
        data["weights"],
        data["feature_cols"],
        config,
    )
    pred_fit = model.predict(data["X_te_s"])
    pred = physics_correction(inverse_transform_target(pred_fit, config.target_transform))
    metrics = comprehensive_evaluate(
        data["y_test"],
        pred,
        label=f"XGBoost {config.feature_mode} {config.target_transform}",
    )
    return {
        "feature_mode": config.feature_mode,
        "target_transform": config.target_transform,
        "feature_count": len(data["feature_cols"]),
        "best_iteration": getattr(model, "best_iteration", None),
        **{k: v for k, v in metrics.items() if k != "Model"},
    }


def main():
    base_config = PIMLConfig(constraint_mode="none", use_sample_weights=False)
    experiments = [
        replace(base_config, feature_mode="meteorology", target_transform="none"),
        replace(base_config, feature_mode="meteorology", target_transform="log1p"),
        replace(base_config, feature_mode="combined", target_transform="none"),
        replace(base_config, feature_mode="combined", target_transform="log1p"),
    ]

    rows = []
    for config in experiments:
        row = run_experiment(config)
        rows.append(row)
        print(
            f"{row['feature_mode']} / {row['target_transform']}: "
            f"R2={row['R2']:.4f}, RMSE={row['RMSE']:.4f}, MAE={row['MAE']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(["R2", "RMSE"], ascending=[False, True])
    out_path = Path(base_config.output_dir) / "feature_mode_comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    print("\nFeature mode comparison:")
    print(results.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

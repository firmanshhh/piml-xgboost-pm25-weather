"""Project paths and model configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PIMLConfig:
    filepath: str = str(PROJECT_ROOT / "data" / "processed" / "Xgboost_INPUT_WMO.csv")
    output_dir: str = str(PROJECT_ROOT / "outputs" / "figures_piml_final")
    model_dir: str = str(PROJECT_ROOT / "models")
    target_col: str = "Conc (ug/m3)"
    base_features: List[str] = field(default_factory=lambda:
        [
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
            "glcm_contrast",
        ])
    test_size: float = 0.20
    val_size: float = 0.10
    random_state: int = 42
    time_series_split: bool = True

    n_estimators: int = 1000
    max_depth: int = 3
    learning_rate: float = 0.03
    subsample: float = 0.80
    colsample_bytree: float = 0.80
    colsample_bylevel: float = 0.80
    min_child_weight: int = 4
    gamma: float = 0.2
    reg_alpha: float = 0.3
    reg_lambda: float = 2.0
    early_stopping_rounds: int = 30

    constraint_mode: str = "none"
    use_sample_weights: bool = False
    feature_mode: str = "combined"
    target_transform: str = "log1p"
    n_verification_points: int = 50
    tolerance_factor: float = 0.05
    confidence_level: float = 0.95
    plot_dpi: int = 600
    pm25_max_valid: float = 300.0

    # Periode simulasi: hanya data dalam rentang ini yang digunakan
    sim_start_date: Optional[str] = "2025-12-01"
    sim_end_date: Optional[str] = "2026-03-31"

    def create_output_dir(self):
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

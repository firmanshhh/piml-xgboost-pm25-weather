"""Build data/processed/Xgboost_INPUT_WMO.csv from raw data sources."""

from _bootstrap import add_src_to_path

add_src_to_path()

from piml_pm25.preprocess import build_processed_dataset


if __name__ == "__main__":
    build_processed_dataset()

"""Print and export metric summaries from the latest evaluation cache."""

from pathlib import Path
import pickle

import pandas as pd

from _bootstrap import add_src_to_path

add_src_to_path()

from piml_pm25.config import PIMLConfig


def main():
    config = PIMLConfig()
    cache_path = Path(config.output_dir) / "evaluation_cache.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Evaluation cache not found: {cache_path}. Run scripts/train.py first."
        )

    with open(cache_path, "rb") as f:
        results = pickle.load(f)

    rows = [results["metrics"]]
    if results.get("metrics_orig") is not None:
        rows.append(results["metrics_orig"])

    metrics_df = pd.DataFrame(rows)
    summary_path = Path(config.output_dir) / "metrics_summary.csv"
    metrics_df.to_csv(summary_path, index=False)

    print(metrics_df.to_string(index=False))
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()

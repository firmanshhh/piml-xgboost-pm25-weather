"""Train PIML and baseline models, then save artifacts and evaluation cache."""

from _bootstrap import add_src_to_path

add_src_to_path()

from piml_pm25.model import run_pipeline


if __name__ == "__main__":
    run_pipeline(make_plots=False, train_baseline=True)

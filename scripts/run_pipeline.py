"""Run training, evaluation, and plotting end to end."""

from _bootstrap import add_src_to_path

add_src_to_path()

from piml_pm25.pipeline import run_pipeline


if __name__ == "__main__":
    run_pipeline(make_plots=True, train_baseline=True)

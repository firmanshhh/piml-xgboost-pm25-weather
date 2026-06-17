"""Regenerate plots from the latest evaluation cache."""

from _bootstrap import add_src_to_path

add_src_to_path()

from piml_pm25.plotting import generate_plots_from_cache


if __name__ == "__main__":
    generate_plots_from_cache()

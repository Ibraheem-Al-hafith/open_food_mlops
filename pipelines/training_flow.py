"""Training flow CLI pipeline runner."""

import argparse

from open_food_mlops.experiments.runner import run_experiment as run_pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MLOps Training Pipeline")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to experiment config YAML"
    )
    args = parser.parse_args()
    run_pipeline(args.config)
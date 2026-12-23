"""Run one experiment from a YAML config, shared by every training entry point."""

import yaml

from open_food_mlops.config.schemas import ExperimentPlan
from open_food_mlops.experiments.orchestrator import ExperimentOrchestrator
from open_food_mlops.utils.logger import setup_logging


def run_experiment(config_path: str) -> None:
    """Load experiment configuration and execute the orchestrator pipeline."""
    setup_logging()
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    plan = ExperimentPlan(**raw_config)
    orchestrator = ExperimentOrchestrator(plan)
    selection_result = orchestrator.run()

    if selection_result.champion:
        print(f"Pipeline Succeeded! Winner: {selection_result.champion.model_name}")
    else:
        print("Pipeline Execution Completed: No models passed quality gates.")

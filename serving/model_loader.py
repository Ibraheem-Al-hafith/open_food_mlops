"""Champion model loading for the offline jobs.

The REST API keeps its own stricter loader in ``serving.app``: it has no
run-search fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Tuple

import mlflow

logger = logging.getLogger(__name__)


def load_champion_model(
    tracking_uri: str,
    experiment_name: str,
) -> Tuple[Any, str]:
    """Load champion model using MLflow model registry production alias, with fallback."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()

    alias_uri = "models:/open_food_champion@production"
    try:
        logger.info("Attempting loading champion model from registry alias: %s", alias_uri)
        model = mlflow.pyfunc.load_model(alias_uri)
        return model, "alias:production"
    except Exception as exc:
        logger.warning("Alias lookup failed for %s: %s. Falling back to run search.", alias_uri, exc)

    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise RuntimeError(f"MLflow experiment '{experiment_name}' does not exist.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.macro_f1 DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError(f"No finished runs found in MLflow experiment '{experiment_name}'.")

    run_id = runs[0].info.run_id
    model_uri = f"runs:/{run_id}/model"
    logger.info("Loading model fallback from run URI: %s", model_uri)
    return mlflow.pyfunc.load_model(model_uri), run_id

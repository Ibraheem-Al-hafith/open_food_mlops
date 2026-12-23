"""Integration test verifying full Orchestrator pipeline run across models."""

import mlflow
import numpy as np
import pandas as pd

from open_food_mlops.config.features import FEATURE_COLUMNS, TARGET_COLUMN
from open_food_mlops.config.schemas import ExperimentPlan
from open_food_mlops.config.settings import settings
from open_food_mlops.experiments.orchestrator import ExperimentOrchestrator


def test_end_to_end_orchestrator_flow(tmp_path, monkeypatch):
    """Trains, selects and registers a champion entirely inside ``tmp_path``."""
    # 1. Isolate MLflow and local artifacts. The orchestrator reads both from
    #    settings, so without this it would use the real registry and data folder.
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setattr(settings, "mlflow_tracking_uri", tracking_uri)
    monkeypatch.setattr(settings, "base_dir", tmp_path)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.chdir(tmp_path)  # MLflow writes ./mlruns relative to here

    # 2. Synthetic dataset: four classes that are easy to separate
    rng = np.random.default_rng(42)
    target = np.tile([0, 1, 2, 3], 20)
    data = pd.DataFrame(
        {
            column: target * 10 + rng.random(len(target))
            for column in FEATURE_COLUMNS
        }
    )
    data[TARGET_COLUMN] = target
    csv_file = tmp_path / "food_data.csv"
    data.to_csv(csv_file, index=False)

    # 3. Experiment plan matching the current schema
    plan = ExperimentPlan(
        name="integration_test_exp",
        data={"data_path": str(csv_file), "n_splits": 2},
        models=[
            {"name": "decision_tree", "params": {"max_depth": 3}},
            {"name": "logistic_regression", "params": {"max_iter": 100}},
        ],
        selection={"gates": {"accuracy": 0.50}},
        tracking={"experiment_name": "integration_tests"},
    )

    # 4. Run
    orchestrator = ExperimentOrchestrator(plan)
    assert orchestrator.tracker.tracking_uri == tracking_uri
    selection_result = orchestrator.run()

    # 5. A champion was chosen and registered in the temporary registry
    assert selection_result.champion is not None
    assert selection_result.champion.model_name in {
        "decision_tree",
        "logistic_regression",
    }
    assert "accuracy" in selection_result.champion.metrics

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    version = client.get_model_version_by_alias("open_food_champion", "production")
    assert version.version

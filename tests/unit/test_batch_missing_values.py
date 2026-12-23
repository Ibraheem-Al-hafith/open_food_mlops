"""Batch inference must pass missing values through, as training does."""

import numpy as np
import pandas as pd

from open_food_mlops.config.features import FEATURE_COLUMNS
from pipelines import batch_inference_flow as batch
from serving.prediction_store import PredictionStore


def test_missing_values_are_not_replaced_with_zero(tmp_path, monkeypatch):
    received = {}

    class RecordingModel:
        def predict(self, features):
            received["features"] = features.copy()
            return np.zeros(len(features), dtype=int)

    monkeypatch.setattr(batch, "load_champion_model", lambda **_: (RecordingModel(), "test"))

    row = {name: 1.0 for name in FEATURE_COLUMNS}
    row["water_100g"] = np.nan
    row["fat_100g"] = np.inf  # infinities are treated as missing
    data_path = tmp_path / "batch.csv"
    pd.DataFrame([row]).to_csv(data_path, index=False)
    db_path = tmp_path / "predictions.db"

    batch.run_batch_inference(str(data_path), db_path)

    stored = PredictionStore(db_path).read_predictions_dataframe()
    for frame in (received["features"], stored):
        assert frame[["water_100g", "fat_100g"]].isna().all(axis=None)
        assert frame.loc[0, "energy_100g"] == 1.0

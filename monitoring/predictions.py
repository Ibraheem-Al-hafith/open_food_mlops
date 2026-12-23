"""Prediction loading shared by the monitoring and evaluation jobs."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from serving.prediction_store import PredictionStore

logger = logging.getLogger(__name__)


def load_predictions_dataframe(predictions_path: str | Path) -> pd.DataFrame:
    """Load predictions seamlessly from either a SQLite store or Parquet file."""
    path = Path(predictions_path)
    if not path.exists():
        raise FileNotFoundError(f"Prediction store non-existent: {path}")

    if path.suffix in [".db", ".sqlite"]:
        logger.info("Loading predictions from SQLite database: %s", path)
        return PredictionStore(db_path=path).read_predictions_dataframe()

    logger.info("Loading predictions from Parquet file: %s", path)
    return pd.read_parquet(path)

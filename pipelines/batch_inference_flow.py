"""Batch inference execution pipeline runner with canonical class mapping and sanitization."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd

from open_food_mlops.config.features import FEATURE_COLUMNS
from open_food_mlops.config.settings import settings
from open_food_mlops.utils.logger import setup_logging
from serving.inference import predict_with_confidence, to_nova_groups, validate_probabilities
from serving.model_loader import load_champion_model
from serving.prediction_store import PredictionStore

logger = logging.getLogger(__name__)


def extract_batch_predictions(
    model: Any, input_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """Execute batch inference (kept for backward compatibility).

    Delegates to :func:`serving.inference.predict_with_confidence` so that batch,
    reference and online predictions share one implementation.
    """
    return predict_with_confidence(model, input_df)


def run_batch_inference(
    data_path: str,
    output_store_path: str | Path | None = None,
    sample_size: int | None = None,
) -> None:
    """Read dataset, sanitize features, execute batch inference, and persist results."""
    logger.info("Starting batch inference pipeline...")

    if output_store_path is None:
        output_store_path = settings.predictions_path

    input_file = Path(data_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input batch data path not found: {data_path}")

    df = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)

    if sample_size and len(df) > sample_size:
        logger.info("Subsampling batch data to %d rows.", sample_size)
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    product_codes = None
    if "product_code" in df.columns:
        product_codes = df["product_code"].astype(str).tolist()
    elif "code" in df.columns:
        product_codes = df["code"].astype(str).tolist()

    missing_features = [f for f in FEATURE_COLUMNS if f not in df.columns]
    if missing_features:
        raise ValueError(f"Input batch dataset missing required features: {missing_features}")

    # Canonical Feature Extraction & Sanitization
    feature_df = df[FEATURE_COLUMNS].copy().astype(float)
    # Keep gaps as NaN, as training saw them: a missing value is not a measured zero.
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)

    model, run_id = load_champion_model(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
    )

    raw_preds, max_probs = extract_batch_predictions(model, feature_df)
    nova_groups = to_nova_groups(raw_preds)
    max_probs = validate_probabilities(max_probs)

    store = PredictionStore(db_path=output_store_path)

    logger.info("Persisting %d batch predictions to store %s...", len(feature_df), output_store_path)
    for idx, row in feature_df.iterrows():
        p_code = product_codes[idx] if product_codes else "unknown"
        store.record_prediction(
            features=row.to_dict(),
            prediction=int(nova_groups[idx]),
            probability=round(float(max_probs[idx]), 4),
            model_version=run_id,
            product_code=p_code,
        )

    logger.info("Batch inference completed successfully. Processed %d records.", len(feature_df))


def main() -> None:
    """CLI driver for batch inference pipeline."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Run MLOps Batch Inference Flow")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(settings.ground_truth_path),
        help="Path to feature dataset for batch prediction.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Optional override for the SQLite prediction database path.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional row sampling count.",
    )
    args = parser.parse_args()

    run_batch_inference(
        data_path=args.data_path,
        output_store_path=args.output_path,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()

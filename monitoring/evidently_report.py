"""Evidently data drift report generator enforcing schema alignment."""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from open_food_mlops.config.features import FEATURE_COLUMNS
from open_food_mlops.config.settings import settings
from open_food_mlops.utils.logger import setup_logging
from monitoring.predictions import load_predictions_dataframe

logger = logging.getLogger(__name__)


def push_drift_metrics(
    dataset_drift: float,
    share_drifted: float,
    job_name: str,
    gateway_url: str = settings.pushgateway_url,
) -> None:
    """Push Evidently drift metrics to Prometheus Pushgateway."""
    registry = CollectorRegistry()
    Gauge("evidently_dataset_drift", "1 if dataset drifted else 0", registry=registry).set(dataset_drift)
    Gauge("evidently_share_of_drifted_columns", "Percentage of drifted features", registry=registry).set(share_drifted)

    try:
        push_to_gateway(gateway_url, job=job_name, registry=registry)
        logger.info("Pushed drift metrics to Pushgateway for job: %s", job_name)
    except Exception as e:
        logger.warning("Failed to push drift metrics to Pushgateway: %s", e)


def extract_drift_summary(report_dict: dict) -> tuple[float, float]:
    """Return ``(dataset_drift, share_of_drifted_columns)`` from an Evidently report.

    The dataset counts as drifted when the share reaches the report's ``drift_share``.

    Raises:
        RuntimeError: If the report has no drifted-columns metric.
    """
    for metric in report_dict.get("metrics", []):
        if metric.get("metric_name", "").startswith("DriftedColumnsCount("):
            share = float(metric["value"]["share"])
            is_drifted = 1.0 if share >= float(metric["config"]["drift_share"]) else 0.0
            return is_drifted, share

    raise RuntimeError("Evidently report did not contain DriftedColumnsCount.")


def generate_drift_reports(
    reference_path: str = str(settings.reference_data_path),
    current_path: str = str(settings.predictions_path),
    output_dir: str = str(settings.reports_dir),
    gateway_url: str = settings.pushgateway_url,
    job_name: str = "batch_evidently_feature_drift",
) -> Path:
    """Generate feature drift report using Evidently and push metrics."""
    ref_file = Path(reference_path)
    curr_file = Path(current_path)

    if not ref_file.exists():
        raise FileNotFoundError(f"Reference data missing: {ref_file}")

    ref_df = pd.read_parquet(ref_file)
    curr_df = load_predictions_dataframe(curr_file)

    feature_cols = [col for col in FEATURE_COLUMNS if col in ref_df.columns and col in curr_df.columns]

    drift_report = Report(metrics=[DataDriftPreset()])
    result = drift_report.run(reference_data=ref_df[feature_cols], current_data=curr_df[feature_cols])

    reports_dir = Path(output_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / f"data_drift_{datetime.date.today().isoformat()}.html"
    result.save_html(str(report_file))

    is_drifted, share_drifted = extract_drift_summary(result.dict())

    push_drift_metrics(is_drifted, share_drifted, job_name=job_name, gateway_url=gateway_url)
    return report_file


if __name__ == "__main__":
    setup_logging()
    generate_drift_reports()

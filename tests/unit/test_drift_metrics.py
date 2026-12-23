"""Feature drift values must come from the report, never silently default to zero."""

import pandas as pd
import pytest
from evidently import Report
from evidently.presets import DataDriftPreset

from monitoring.evidently_report import extract_drift_summary


def _summary(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[float, float]:
    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=current)
    return extract_drift_summary(result.dict())


@pytest.fixture
def reference():
    return pd.DataFrame({"a": range(200), "b": range(200)}, dtype=float)


def test_shifted_data_is_reported_as_drift(reference):
    assert _summary(reference, reference + 1000) == (1.0, 1.0)


def test_identical_data_is_not_drift(reference):
    assert _summary(reference, reference.copy()) == (0.0, 0.0)


def test_missing_metric_raises():
    with pytest.raises(RuntimeError):
        extract_drift_summary({"metrics": []})

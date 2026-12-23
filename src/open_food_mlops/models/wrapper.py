"""Custom MLflow PyFunc wrapper combining feature pre-processing and model inference."""

from __future__ import annotations

import logging
from typing import Any, Optional

import mlflow.pyfunc
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class NovaPipelineWrapper(mlflow.pyfunc.PythonModel):
    """Encapsulates feature transformer and estimator into a single MLflow PyFunc model."""

    def __init__(self, pipeline: Any, model: Any) -> None:
        """Initialize wrapper with fitted pipeline and model components."""
        self.pipeline = pipeline
        self.model = model

    def _estimator(self) -> Any:
        """Un-nest the underlying scikit-learn estimator from our model adapter."""
        estimator = getattr(self.model, "estimator_", self.model)
        return getattr(self.model, "model", estimator)

    @property
    def classes_(self) -> np.ndarray:
        """Class labels, in the column order of :meth:`predict_proba`."""
        return self._estimator().classes_

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        """Transform input features and return class probabilities."""
        return self._estimator().predict_proba(self.pipeline.transform(model_input))

    def predict(
        self, context: mlflow.pyfunc.PythonModelContext, model_input: pd.DataFrame
    ) -> np.ndarray:
        """Transform input features and compute class predictions safely."""
        transformed_input = self.pipeline.transform(model_input)

        estimator = self._estimator()

        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(transformed_input)
            classes = getattr(estimator, "classes_", None)
            best_idx = np.argmax(probs, axis=1)

            if classes is not None:
                return np.array([classes[i] for i in best_idx])
            return best_idx

        return estimator.predict(transformed_input)

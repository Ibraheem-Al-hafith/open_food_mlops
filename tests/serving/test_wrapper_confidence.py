"""A saved champion model must report real probabilities, not a constant 1.0."""

import mlflow
import numpy as np
import pandas as pd

import open_food_mlops.models.implementations  # noqa: F401 - registers the models
from open_food_mlops.config.features import FEATURE_COLUMNS
from open_food_mlops.features.builder import get_feature_pipeline
from open_food_mlops.models.registry import get_model_class
from open_food_mlops.models.wrapper import NovaPipelineWrapper
from serving.inference import predict_with_confidence


def test_saved_wrapper_reports_real_confidence(tmp_path):
    # Random features against evenly spread labels, so the model cannot be certain
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.random((80, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    target = pd.Series(np.tile([0, 1, 2, 3], 20))

    pipeline = get_feature_pipeline()
    model = get_model_class("logistic_regression")({"max_iter": 200})
    model.fit(pipeline.fit_transform(features), target)

    # Save and reload through MLflow, as production does. No server is needed.
    path = str(tmp_path / "model")
    mlflow.pyfunc.save_model(
        path=path,
        python_model=NovaPipelineWrapper(pipeline=pipeline, model=model),
        pip_requirements=[],
    )
    loaded = mlflow.pyfunc.load_model(path)

    labels, confidences = predict_with_confidence(loaded, features)

    np.testing.assert_array_equal(labels, loaded.predict(features))
    assert ((confidences > 0.0) & (confidences < 1.0)).all()

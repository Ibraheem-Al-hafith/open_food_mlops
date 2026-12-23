"""Unit tests for the dataset partitioning in ``open_food_mlops.data.splitting``."""

import pandas as pd
import pytest

# Import the module, not ``TestConfig``: pytest would try to collect a "Test*" class.
from open_food_mlops.data import splitting


@pytest.fixture
def synthetic_dataframe():
    """A balanced four-class dataset with a unique value per row."""
    return pd.DataFrame(
        {
            "feature1": range(100),
            "feature2": range(100, 200),
            "nova_group": [1, 2, 3, 4] * 25,
        }
    )


def test_holdout_test_set_isolation(synthetic_dataframe):
    """The test set must never overlap the cross-validation pool."""
    data = splitting.DatasetSplits.from_dataframe(synthetic_dataframe, target="nova_group")

    assert len(data.X_test) == len(data.y_test) == 20
    assert len(data.X_train) == 80
    assert set(data.X_train["feature1"]).isdisjoint(data.X_test["feature1"])
    assert "nova_group" not in data.X_train.columns

    folds = list(data.splits)
    assert len(folds) == 5
    for fold in folds:
        assert len(fold.X_train) == 64
        assert len(fold.X_validation) == 16
        assert set(fold.X_validation["feature1"]).isdisjoint(data.X_test["feature1"])


def test_sample_fraction_reduces_dataset(synthetic_dataframe):
    config = splitting.DataSplitConfig(sample_fraction=0.4)
    data = splitting.DatasetSplits.from_dataframe(
        synthetic_dataframe, target="nova_group", config=config
    )

    assert len(data.X_train) + len(data.X_test) == 40


def test_invalid_target_raises_value_error(synthetic_dataframe):
    with pytest.raises(ValueError, match="Target column 'invalid_target'"):
        splitting.DatasetSplits.from_dataframe(synthetic_dataframe, target="invalid_target")

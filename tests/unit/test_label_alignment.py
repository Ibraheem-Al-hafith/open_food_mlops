"""Ground truth (0-3) and stored predictions (NOVA 1-4) must line up."""

import pandas as pd
import pytest

from pipelines.evaluate_performance import align_nova_labels


def test_alignment_holds_when_nova_4_is_absent():
    y_true, y_pred = align_nova_labels(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))

    assert y_true.tolist() == y_pred.tolist() == [1, 2, 3]


def test_unexpected_encoding_raises():
    with pytest.raises(ValueError, match="Ground truth"):
        align_nova_labels(pd.Series([1, 2, 4]), pd.Series([1, 2, 4]))

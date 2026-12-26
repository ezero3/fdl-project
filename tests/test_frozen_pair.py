"""Synthetic holdout scoring checks. No test map, checkpoint or tuning is needed."""

from hashlib import sha256

import numpy as np
import pytest

from fdl_project.constants import CLASS_NAMES, NUM_CLASSES
from fdl_project.evaluation import save_class_weights
from fdl_project.evaluation.holdout import score_frozen_pair


@pytest.fixture
def pair(tmp_path):
    truth = np.arange(NUM_CLASSES)
    plain = np.eye(NUM_CLASSES)
    averaged = plain.copy()
    averaged[0, :2] = [0.6, 0.4]
    averaged[2, :3] = [0.8, 0, 0.2]
    weights = np.ones(NUM_CLASSES)
    weights[1] = 2
    path = save_class_weights(weights, tmp_path / "weights.json")
    return dict(
        row_indices=truth + 500,
        true_indices=truth,
        plain=plain,
        tta=averaged,
        class_names=CLASS_NAMES,
        weights_path=path,
        weights_sha256=sha256(path.read_bytes()).hexdigest(),
    )


def test_frozen_decisions_use_the_correct_views_and_weights(pair):
    results = score_frozen_pair(**pair)
    assert set(results) == {"plain", "tta_weighted"}
    assert results["plain"].metrics["accuracy"] == 1
    adjusted = results["tta_weighted"]
    assert adjusted.split_name == "test"
    assert adjusted.confusion_matrix[0, 1] == adjusted.confusion_matrix[2, 0] == 1
    assert adjusted.confusion_matrix.trace() == NUM_CLASSES - 2
    assert "confidence" not in adjusted.predictions
    np.testing.assert_array_equal(adjusted.predictions.row_index, pair["row_indices"])


def test_changes_in_ground_truth_cannot_change_predictions(pair):
    before = score_frozen_pair(**pair)
    pair["true_indices"] = pair["true_indices"][::-1]
    after = score_frozen_pair(**pair)
    for name in before:
        np.testing.assert_array_equal(
            before[name].predictions.predicted_index,
            after[name].predictions.predicted_index,
        )


def test_rejects_replaced_weights_even_if_encoding_matches(pair):
    save_class_weights(np.ones(NUM_CLASSES), pair["weights_path"])
    with pytest.raises(ValueError, match="digest mismatch"):
        score_frozen_pair(**pair)


@pytest.mark.parametrize("digest", ["", None])
def test_digest_is_mandatory(pair, digest):
    pair["weights_sha256"] = digest
    with pytest.raises(ValueError, match="Missing"):
        score_frozen_pair(**pair)


def test_refuse_reordered_columns(pair):
    pair["class_names"] = CLASS_NAMES[::-1]
    with pytest.raises(ValueError, match="column order"):
        score_frozen_pair(**pair)


@pytest.mark.parametrize("field", ["plain", "tta"])
@pytest.mark.parametrize("value", [np.nan, -1.0, 3.0])
def test_rejects_damaged_views(pair, field, value):
    pair[field][0, 0] = value
    with pytest.raises(ValueError, match="probabilities"):
        score_frozen_pair(**pair)


def test_rejects_duplicate_rows(pair):
    pair["row_indices"][1] = pair["row_indices"][0]
    with pytest.raises(ValueError, match="unique"):
        score_frozen_pair(**pair)

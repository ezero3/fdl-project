"""Score a single, previously collected pair of holdout probability arrays."""

from pathlib import Path

import numpy as np

from fdl_project.constants import CLASS_NAMES
from fdl_project.evaluation.metrics import EvaluationResult, evaluate_predictions
from fdl_project.evaluation.postprocessing import (
    apply_class_weights,
    load_class_weights,
)
from fdl_project.evaluation.validation import check_probabilities


def score_frozen_pair(
    *,
    row_indices: np.ndarray,
    true_indices: np.ndarray,
    plain: np.ndarray,
    tta: np.ndarray,
    class_names: tuple[str, ...],
    weights_path: Path,
    weights_sha256: str,
) -> dict[str, EvaluationResult]:
    """Reuse the identity view and the D4 mean. Never fit a rule on holdout labels.

    The caller must align both arrays to the persisted test indices and supply
    the weight digest recorded for this checkpoint before holdout inference.
    """
    if tuple(class_names) != CLASS_NAMES:
        raise ValueError("Unexpected probability column order")
    if not weights_sha256:
        raise ValueError("Missing frozen class weight digest")
    weights = load_class_weights(weights_path, expected_sha256=weights_sha256)
    for values in (plain, tta):
        check_probabilities(values, len(row_indices))

    # Multipliers affect the decision only. A raw softmax maximum may not
    # describe the chosen class, so report hard decisions without confidence.
    predictions = {
        "plain": plain.argmax(axis=1),
        "tta_weighted": apply_class_weights(tta, weights),
    }
    return {
        name: evaluate_predictions(
            true_indices,
            decisions,
            row_indices=row_indices,
            split_name="test",
        )
        for name, decisions in predictions.items()
    }

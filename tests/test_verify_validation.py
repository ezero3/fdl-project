"""Regression tests for the credential-free validation command."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFY = runpy.run_path(str(ROOT / "scripts" / "verify_validation.py"))
FOLDER = ROOT / "output" / "class_imbalance"


def test_recalculate_archived_metrics():
    metrics, per_class, confusion, strategies = VERIFY["verify"]()
    assert metrics["macro_f1"] == pytest.approx(0.79564446)
    assert metrics["accuracy"] == pytest.approx(0.95620248)
    assert metrics["balanced_accuracy"] == pytest.approx(0.81997193)
    assert confusion.to_numpy().sum() == 34_591
    assert confusion.loc["Scratch", "Scratch"] == 80
    np.testing.assert_array_equal(confusion.sum(axis=1), per_class.support)
    assert strategies.loc["unweighted_ce", "macro_f1"] == pytest.approx(0.72855375)
    assert strategies.loc["inverse_sqrt_sampler", "macro_f1"] == pytest.approx(
        0.79546312
    )


@pytest.fixture(scope="module")
def archived():
    folder = ROOT / "data" / "splits"
    manifest = pd.read_csv(folder / "labeled_split_manifest.csv", index_col="row_index")
    return (
        pd.read_csv(
            FOLDER / "selected_validation" / "predictions.csv", index_col="row_index"
        ),
        manifest[manifest.split == "validation"],
        np.load(folder / "validation_indices.npy", allow_pickle=False),
    )


def test_order_independent_and_split_strict(archived):
    rows, manifest, indices = archived
    truth, predicted = VERIFY["check_predictions"](rows.iloc[::-1], manifest, indices)
    np.testing.assert_array_equal(truth, rows.loc[indices, "true_index"])
    np.testing.assert_array_equal(predicted, rows.loc[indices, "predicted_index"])
    with pytest.raises(ValueError, match="frozen validation"):
        VERIFY["check_predictions"](
            rows.rename(index={rows.index[0]: -1}), manifest, indices
        )
    with pytest.raises(ValueError, match="Duplicate"):
        VERIFY["check_predictions"](pd.concat([rows, rows.iloc[:1]]), manifest, indices)


@pytest.mark.parametrize(
    "column,value,message",
    [
        ("true_label", "invalid", "true class order"),
        ("predicted_index", -1, "predicted class index"),
        ("probability_none", np.nan, "Invalid probability"),
        ("confidence", -1.0, "Confidence"),
    ],
)
def test_corrupt_prediction_rejected(archived, column, value, message):
    rows, manifest, indices = archived
    bad = rows.copy()
    bad.loc[rows.index[0], column] = value
    with pytest.raises(ValueError, match=message):
        VERIFY["check_predictions"](bad, manifest, indices)


def test_strategy_means_require_screening_and_both_confirmation_runs():
    runs = pd.read_csv(FOLDER / "run_summary.csv")
    summary = pd.read_csv(FOLDER / "strategy_summary.csv", index_col="strategy")
    with pytest.raises(ValueError, match="seeds"):
        VERIFY["compare_strategies"](runs[runs.seed != 86], summary)
    summary.loc["unweighted_ce", "macro_f1_mean"] += 0.01
    with pytest.raises(ValueError, match="unweighted_ce"):
        VERIFY["compare_strategies"](runs, summary)

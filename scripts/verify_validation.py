"""Recalculate the archived imbalance experiment without raw maps or checkpoints."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from fdl_project.constants import CLASS_NAMES
from fdl_project.data.datasets import load_split_indices

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "weighted_f1")
STRATEGIES = ("unweighted_ce", "inverse_sqrt_ce", "inverse_sqrt_sampler")
SEEDS = (86, 87, 88)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_values(observed, expected, label, atol=1e-10):
    if not np.allclose(observed, expected, rtol=0, atol=atol):
        raise ValueError(f"{label} differs from the archived result")


def check_predictions(predictions, manifest, indices):
    """Align rows by source index. Reordering the CSV must not affect the scores."""
    require(predictions.index.is_unique, "Duplicate prediction row")
    require(manifest.index.is_unique, "Duplicate manifest row")
    require(
        len(indices) == len(predictions) == len(manifest) == 34_591
        and np.array_equal(np.sort(indices), np.sort(predictions.index))
        and np.array_equal(np.sort(indices), np.sort(manifest.index)),
        "Rows must cover exactly the frozen validation split",
    )
    ordered = predictions.loc[indices]
    truth = ordered.true_index.to_numpy()
    predicted = ordered.predicted_index.to_numpy()
    for prefix, values in (("true", truth), ("predicted", predicted)):
        require(
            values.dtype.kind in "iu"
            and np.isin(values, range(len(CLASS_NAMES))).all(),
            f"Invalid {prefix} class index",
        )
        require(
            np.array_equal(np.asarray(CLASS_NAMES)[values], ordered[f"{prefix}_label"]),
            f"Wrong {prefix} class order",
        )
    require(
        np.array_equal(ordered.true_label, manifest.loc[indices, "failureType"]),
        "Validation labels disagree with the manifest",
    )
    probs = ordered[[f"probability_{name}" for name in CLASS_NAMES]].to_numpy()
    require(((0 <= probs) & (probs <= 1)).all(), "Invalid probability")
    check_values(probs.sum(axis=1), 1.0, "Probability sum", atol=1e-6)
    require(np.array_equal(probs.argmax(axis=1), predicted), "Wrong predicted class")
    check_values(probs.max(axis=1), ordered.confidence, "Confidence", atol=1e-6)
    return truth, predicted


def score(truth, predicted):
    labels = range(len(CLASS_NAMES))
    matrix = confusion_matrix(truth, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    details = pd.DataFrame(
        dict(precision=precision, recall=recall, f1=f1, support=support),
        index=CLASS_NAMES,
    )
    metrics = dict(
        macro_f1=f1.mean(),
        balanced_accuracy=recall.mean(),
        accuracy=np.trace(matrix) / matrix.sum(),
        weighted_f1=np.average(f1, weights=support),
    )
    return (
        metrics,
        details,
        pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES),
    )


def compare_strategies(runs, summary):
    """Seed 86 is the screening run. Seeds 87 and 88 confirm the three selected strategies."""
    require(
        summary.index.is_unique and set(summary.index) == set(STRATEGIES),
        "Wrong strategies",
    )
    grouped = {}
    for name in STRATEGIES:
        rows = runs[runs.strategy == name].sort_values("seed")
        require(
            rows.seed.tolist() == list(SEEDS)
            and rows.phase.tolist() == ["screening", "confirmation", "confirmation"]
            and summary.loc[name, "runs"] == len(SEEDS),
            f"Wrong seeds or phases for {name}",
        )
        values = rows[list(METRICS)]
        require(np.isfinite(values).all().all(), "Non-finite run metric")
        grouped[name] = values.mean()
        for metric in METRICS:
            check_values(
                grouped[name][metric], summary.loc[name, metric + "_mean"], name
            )
        for metric in ("macro_f1", "balanced_accuracy"):
            check_values(
                values[metric].std(ddof=1),
                summary.loc[name, metric + "_std"],
                name + " std",
            )
    return pd.DataFrame(grouped).T


def verify(root=ROOT):
    folder = root / "output" / "class_imbalance"
    selected = folder / "selected_validation"
    splits = root / "data" / "splits"
    saved = json.loads((selected / "metrics.json").read_bytes())
    require(
        saved["split_name"] == "validation"
        and saved["metadata"]["test_set_used"] is False
        and saved["metadata"]["representative_seed"] == 88
        and saved["metadata"]["strategy"] == "inverse_sqrt_sampler"
        and tuple(saved["class_names"]) == CLASS_NAMES,
        "Expected the original seed 88 validation run",
    )
    manifest = pd.read_csv(splits / "labeled_split_manifest.csv", index_col="row_index")
    predictions = pd.read_csv(selected / "predictions.csv", index_col="row_index")
    truth, predicted = check_predictions(
        predictions,
        manifest[manifest.split == "validation"],
        load_split_indices(splits, "validation"),
    )
    metrics, details, matrix = score(truth, predicted)
    archived = pd.read_csv(selected / "per_class_metrics.csv", index_col="class_name")
    require(
        tuple(archived.index) == CLASS_NAMES
        and archived.class_index.tolist() == list(range(9)),
        "Wrong per-class order",
    )
    check_values(details, archived[list(details.columns)], "Per-class metrics")
    require(saved["metrics"]["num_samples"] == len(truth), "Wrong sample count")
    runs = pd.read_csv(folder / "run_summary.csv")
    means = compare_strategies(
        runs, pd.read_csv(folder / "strategy_summary.csv", index_col="strategy")
    )
    representative = runs[
        (runs.strategy == "inverse_sqrt_sampler") & (runs.seed == 88)
    ].iloc[0]
    for key, value in metrics.items():
        check_values(value, saved["metrics"][key], key)
        check_values(value, representative[key], "Seed 88 " + key)
    return metrics, details, matrix, means


if __name__ == "__main__":
    metrics, details, matrix, means = verify()
    print("Validation only | inverse_sqrt_sampler | seed 88 | 34,591 saved predictions")
    print(pd.Series(metrics).to_string(float_format="{:.6f}".format))
    print(details.to_string(float_format="{:.6f}".format))
    print("\nConfusion matrix (rows = observed, columns = predicted)")
    print(matrix.to_string())
    print("\nMeans from the run summaries for seeds 86, 87 and 88")
    print(means.to_string(float_format="{:.6f}".format))
    print("\nAll archived validation checks passed.")

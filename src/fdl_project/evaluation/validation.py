"""Resumable validation predictions and paired post-hoc comparisons."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from fdl_project.constants import CLASS_NAMES, NUM_CLASSES
from fdl_project.evaluation import (
    apply_class_weights,
    bootstrap_evaluation,
    evaluate_predictions,
    save_class_weights,
    tune_class_weights,
)


def check_probabilities(values: np.ndarray, size: int) -> None:
    """Validate a batch of softmax probabilities in the project class order."""
    if (
        values.shape != (size, NUM_CLASSES)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid class probabilities")


def collect_blocks(root: Path, key: str, ids, truth, predict, *, block_size=1024):
    """Reuse complete blocks only for an identical run, row order and ground truth."""
    if len(ids) != len(truth) or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected distinct validation rows with matching labels")
    root.mkdir(exist_ok=True, parents=True)
    marker = root / "key"
    if marker.exists():
        if marker.read_text(encoding="utf-8") != key:
            raise ValueError("Incompatible validation cache. Use a fresh directory.")
    elif any(root.iterdir()):
        raise ValueError("Missing validation cache key")
    else:
        marker.write_text(key, encoding="utf-8")

    parts = []
    for start in range(0, len(ids), block_size):
        stop = min(start + block_size, len(ids))
        path = root / f"{start:05d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as block:
                if not np.array_equal(
                    block["ids"], ids[start:stop]
                ) or not np.array_equal(block["truth"], truth[start:stop]):
                    raise ValueError("Cached validation rows or labels disagree")
                plain, tta = block["plain"], block["tta"]
        else:
            plain, tta = predict(start, stop)
        for values in (plain, tta):
            check_probabilities(values, stop - start)
        if not path.exists():
            with NamedTemporaryFile(dir=root, delete=False) as handle:
                np.savez(
                    handle,
                    ids=ids[start:stop],
                    truth=truth[start:stop],
                    plain=plain,
                    tta=tta,
                )
            Path(handle.name).replace(path)
        parts.append((plain, tta))
    return tuple(np.concatenate(group) for group in zip(*parts, strict=True))


def compare_validation(root: Path, ids, truth, plain, tta, *, seed=86, resamples=1000):
    """Fit on validation once. All intervals condition on fixed decisions."""
    for values in (plain, tta):
        check_probabilities(values, len(ids))
    weights, _ = tune_class_weights(tta, truth)
    predictions = {
        "plain": plain.argmax(axis=1),
        "tta": tta.argmax(axis=1),
        "tta_weighted": apply_class_weights(tta, weights),
    }
    rows = []
    for mode, labels in predictions.items():
        result = evaluate_predictions(
            truth, labels, row_indices=ids, split_name="validation"
        )
        ci = bootstrap_evaluation(result, num_resamples=resamples, seed=seed)
        folder = root / mode
        folder.mkdir(parents=True, exist_ok=True)
        if mode == "tta_weighted":
            save_class_weights(weights, folder / "class_weights.json")
        ci.aggregate.to_csv(folder / "metrics.csv", index=False)
        per_class = result.per_class_metrics.merge(
            ci.per_class[["class_name", "ci_lower", "ci_upper", "standard_error"]],
            on="class_name",
            validate="one_to_one",
        )
        per_class.to_csv(folder / "per_class.csv", index=False)
        pd.DataFrame(
            result.confusion_matrix, index=CLASS_NAMES, columns=CLASS_NAMES
        ).to_csv(folder / "confusion.csv", index_label="true_class")
        macro = ci.aggregate.set_index("metric").loc["macro_f1"]
        rows.append(
            {
                "mode": mode,
                "rows": len(labels),
                **{name: result.metrics[name] for name in ci.aggregate.metric},
                "ci_lower": macro.ci_lower,
                "ci_upper": macro.ci_upper,
                "macro_precision": per_class.precision.mean(),
                "macro_recall": per_class.recall.mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "comparison.csv", index=False)
    return summary

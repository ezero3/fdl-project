"""Recalculate the historical test scores from aggregate counts, without inference."""

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "docs" / "holdout-counts.csv"
SUPPORT = ROOT / "data" / "splits" / "class_counts.csv"
COUNTS_SHA256 = "7e346af815d9bf2fdeb2d1cfde9caf698db3cf16ddb591d1cb71f13ecfcea04b"
MODES = ("plain", "tta_weighted")
# Slide 16, held-out columns in MODES order. These are comparison targets only.
SLIDE = {
    "v32-resnet34_finetune": (0.9016, 0.9156),
    "v32-vit_b_32_finetune": (0.9004, 0.9103),
    "v28-convnext_big_128": (0.8977, 0.9042),
    "v31-dilated_rotation_64": (0.8858, 0.8934),
}


def read_test_support(path):
    with path.open(encoding="utf-8", newline="") as stream:
        (row,) = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    support = {k: int(v) for k, v in row.items() if k != "split"}
    if (
        len(support) != 9
        or min(support.values()) <= 0
        or sum(support.values()) != 17_296
    ):
        raise ValueError("Unexpected frozen test support")
    return support


def calculate(rows, support):
    """Require one complete multiclass count table for each run and mode."""
    groups = {(run, mode): {} for run in SLIDE for mode in MODES}
    for row in rows:
        if len(row) != 6:
            raise ValueError("Expected six count fields")
        run, mode, label, *values = row
        key = run, mode
        if key not in groups or label not in support:
            raise ValueError(f"Unknown run, mode or class: {row[:3]}")
        if label in groups[key]:
            raise ValueError(f"Duplicate count row: {row[:3]}")
        if not all(v.isascii() and v.isdecimal() for v in values):
            raise ValueError("Counts must be non-negative integers")
        tp, fp, fn = map(int, values)
        if tp + fn != support[label]:
            raise ValueError(f"Wrong support for {label} in {key}")
        groups[key][label] = (tp, fp, fn)

    total = sum(support.values())
    results = {}
    for key, counts in groups.items():
        if counts.keys() != support.keys():
            raise ValueError(f"Missing classes for {key}")
        if sum(tp + fp for tp, fp, _ in counts.values()) != total:
            raise ValueError(f"Wrong prediction total for {key}")
        correct = sum(tp for tp, _, _ in counts.values())
        details = {}
        for label in support:
            tp, fp, fn = counts[label]
            if fp + fn > total - correct:
                raise ValueError(f"Inconsistent errors for {label} in {key}")
            details[label] = {
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "support": tp + fn,
            }
        results[key] = {
            "macro_f1": sum(r["f1"] for r in details.values()) / len(support),
            "accuracy": correct / total,
            "classes": details,
        }
    return results


def verify(path=COUNTS):
    # Universal newlines keep the digest stable on Windows checkouts.
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != COUNTS_SHA256:
        raise ValueError("Holdout counts differ from the verified replay")
    rows = csv.reader(text.splitlines())
    if next(rows) != ["model", "mode", "class_name", "tp", "fp", "fn"]:
        raise ValueError("Unexpected count columns")
    return calculate(rows, read_test_support(SUPPORT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-class",
        action="store_true",
        help="Show precision, recall, F1 and support.",
    )
    args = parser.parse_args()
    try:
        scores = verify()
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Holdout check failed: {error}\n")
    print("Frozen test | 17,296 wafers | aggregate counts only")
    print(
        f"{'Run':26} {'Mode':13} {'Macro-F1':>10} {'Accuracy':>10} {'Slide 16':>10}  Match (4 dp)"
    )
    for (run, mode), result in scores.items():
        ref = SLIDE[run][MODES.index(mode)]
        f1 = result["macro_f1"]
        match = "yes" if round(f1, 4) == ref else "no"
        print(
            f"{run:26} {mode:13} {f1:10.7f} {result['accuracy']:10.2%} {ref:10.4f}  {match}"
        )
    if args.per_class:
        for (run, mode), result in scores.items():
            print(f"\n{run} / {mode}")
            print(
                f"{'Class':12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}"
            )
            for label, row in result["classes"].items():
                print(
                    f"{label:12} {row['precision']:10.6f} {row['recall']:10.6f} "
                    f"{row['f1']:10.6f} {row['support']:8d}"
                )


if __name__ == "__main__":
    main()

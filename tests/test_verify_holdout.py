"""Verify the published aggregates without model inference or row-level data."""

import csv
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from fdl_project.constants import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_holdout.py"
CHECK = runpy.run_path(str(SCRIPT))


@pytest.fixture
def rows():
    return list(csv.reader(CHECK["COUNTS"].read_text(encoding="utf-8").splitlines()))[
        1:
    ]


def calculate(rows):
    return CHECK["calculate"](rows, CHECK["read_test_support"](CHECK["SUPPORT"]))


def test_eight_replay_results_and_slide_difference():
    scores = CHECK["verify"]()
    # Full precision replay and count of correct decisions, recorded before export.
    expected = {
        "v32-resnet34_finetune": [
            (0.9015925593847318, 16947),
            (0.9155594777314824, 16998),
        ],
        "v32-vit_b_32_finetune": [
            (0.9004470718865721, 16959),
            (0.9102915828408376, 16992),
        ],
        "v28-convnext_big_128": [
            (0.8976897157292163, 16932),
            (0.9042472197700708, 16959),
        ],
        "v31-dilated_rotation_64": [
            (0.8857060731789529, 16853),
            (0.8933874844186828, 16935),
        ],
    }
    assert len(scores) == 8
    differences = []
    for model, references in expected.items():
        for i, mode in enumerate(("plain", "tta_weighted")):
            score = scores[model, mode]
            f1, correct = references[i]
            assert score["macro_f1"] == pytest.approx(f1, abs=1e-12)
            assert score["accuracy"] == pytest.approx(correct / 17_296, abs=1e-12)
            assert tuple(score["classes"]) == CLASS_NAMES
            if round(score["macro_f1"], 4) != CHECK["SLIDE"][model][i]:
                differences.append((model, mode))
    assert differences == [("v31-dilated_rotation_64", "plain")]


def test_class_metrics_are_derived_from_aggregate_counts(rows):
    results = calculate(reversed(rows))
    scratch = results["v31-dilated_rotation_64", "tta_weighted"]["classes"]["Scratch"]
    assert scratch == pytest.approx(
        {"precision": 91 / 117, "recall": 91 / 119, "f1": 182 / 236, "support": 119}
    )


@pytest.mark.parametrize("filename", ["reproducibility.md", "holdout-replay.md"])
def test_documented_results_match_counts(filename):
    text = (ROOT / "docs" / filename).read_text(encoding="utf-8").replace("**", "")
    scores = CHECK["verify"]()
    names = {
        "v32-resnet34_finetune": "ResNet-34",
        "v32-vit_b_32_finetune": "ViT-B/32",
        "v28-convnext_big_128": "ConvNeXt 128",
        "v31-dilated_rotation_64": "Dilated CNN",
    }
    for model, label in names.items():
        plain, adjusted = (scores[model, mode] for mode in CHECK["MODES"])
        ref_plain, ref_adjusted = CHECK["SLIDE"][model]
        row = (
            f"| {label} | {ref_plain:.4f} | {plain['macro_f1']:.7f} | "
            f"{ref_adjusted:.4f} | {adjusted['macro_f1']:.7f} | "
            f"{plain['accuracy']:.2%} | {adjusted['accuracy']:.2%} |"
        )
        assert row in text.splitlines()


@pytest.mark.parametrize("value", ["-1", "3.5", "", "NaN"])
def test_invalid_counts(rows, value):
    rows[0][3] = value
    with pytest.raises(ValueError, match="non-negative"):
        calculate(rows)


@pytest.mark.parametrize("column", [0, 1, 2])
def test_unexpected_identity(rows, column):
    rows[0][column] = "unknown"
    with pytest.raises(ValueError, match="Unknown"):
        calculate(rows)


def test_missing_or_duplicate_class(rows):
    with pytest.raises(ValueError, match="Missing"):
        calculate(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        calculate(rows + [rows[0]])


@pytest.mark.parametrize("column, reason", [(4, "prediction total"), (5, "support")])
def test_reject_inconsistent_totals(rows, column, reason):
    rows[0][column] = str(int(rows[0][column]) + 1)
    with pytest.raises(ValueError, match=reason):
        calculate(rows)


def test_checksum_allows_windows_line_endings_but_rejects_changes(tmp_path):
    path = tmp_path / "counts.csv"
    text = CHECK["COUNTS"].read_text(encoding="utf-8")
    path.write_bytes(text.replace("\n", "\r\n").encode())
    assert CHECK["verify"](path) == CHECK["verify"]()
    path.write_text(text.replace("Center", "Loc", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        CHECK["verify"](path)


def test_command_works_with_only_two_aggregate_files(tmp_path):
    for source in (SCRIPT, CHECK["SUPPORT"], CHECK["COUNTS"]):
        target = tmp_path / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    # No site packages, project imports, environment path or network services.
    command = [sys.executable, "-I", "-S", "scripts/verify_holdout.py", "--per-class"]
    result = subprocess.run(
        command, cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert result.stdout.count("Scratch") == 8
    assert "0.8857061" in result.stdout
    assert "0.9155595" in result.stdout
    (tmp_path / "docs" / "holdout-counts.csv").write_bytes(b"")
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode == 1
    assert "Holdout check failed" in failed.stderr

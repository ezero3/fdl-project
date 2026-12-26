"""Offline checks for the documented workflow and the frozen split artifacts."""

import json
import re
import runpy
import shlex
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pytest
import torch

from fdl_project.config.loader import load_experiment_config
from fdl_project.constants import CLASS_NAMES
from fdl_project.paths import find_repository_root

ROOT = Path(__file__).resolve().parents[1]
PREPARATION = ROOT / "notebooks" / "preparation"


def test_local_markdown_links():
    documents = [ROOT / "README.md"]
    for folder in ("configs", "data", "docs", "notebooks", "trained-models"):
        documents.extend((ROOT / folder).rglob("*.md"))
    broken = []
    for doc in documents:
        text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.S)
        for link in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", text):
            url = urlsplit(link.strip("<>"))
            if url.scheme or url.netloc or not url.path:
                continue
            target = (doc.parent / unquote(url.path)).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                broken.append((doc.relative_to(ROOT), link))
    assert not broken


@pytest.mark.parametrize(
    "start", [ROOT, ROOT / "notebooks", PREPARATION], ids=["root", "parent", "nested"]
)
def test_preparation_directory(start):
    assert find_repository_root(start) == ROOT


def test_reject_unrelated_working_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="Repository root"):
        find_repository_root(tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        "class_imbalance_analysis",
        "eda_wm811k_validation",
        "preprocessing_comparison",
        "split_data",
    ],
)
def test_preparation_uses_shared_root(name):
    notebook = json.loads((PREPARATION / f"{name}.ipynb").read_bytes())
    source = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    assert "from fdl_project.paths import find_repository_root" in source
    assert "find_repository_root(Path.cwd())" in source
    compile(source, name, "exec")


def test_labeled_rows_and_lots_are_disjoint():
    folder = ROOT / "data" / "splits"
    rows = pd.read_csv(folder / "labeled_split_manifest.csv")
    counts = pd.read_csv(folder / "class_counts.csv", index_col="split")
    assert tuple(counts.columns) == CLASS_NAMES
    assert rows.row_index.is_unique and len(rows) == 172_950
    assert rows[["lotName", "split", "failureType"]].notna().all().all()
    assert rows.groupby("lotName").split.nunique().max() == 1
    for split, size in (("train", 121_063), ("validation", 34_591), ("test", 17_296)):
        subset = rows[rows.split == split]
        assert len(subset) == size
        indices = np.load(folder / f"{split}_indices.npy", allow_pickle=False)
        np.testing.assert_array_equal(np.sort(indices), np.sort(subset.row_index))
        actual = subset.failureType.value_counts().reindex(CLASS_NAMES)
        np.testing.assert_array_equal(actual, counts.loc[split])


def test_readme_commands_parse_without_training(monkeypatch):
    monkeypatch.chdir(ROOT)
    text = (ROOT / "README.md").read_text(encoding="utf-8").replace("\\\n", " ")
    commands = re.findall(r"^uv run --locked python scripts/(.*)$", text, flags=re.M)
    scripts = []
    for command in commands:
        script, *args = shlex.split(command)
        path = ROOT / "scripts" / script
        scripts.append(script)
        if script == "examples/evaluate_dummy_model.py":
            assert path.is_file() and args == ["--output-root", "output/smoke"]
            continue
        monkeypatch.setattr(sys, "argv", [str(path), *args])
        options = runpy.run_path(str(path))["parse_args"]()
        if script == "train.py":
            config = load_experiment_config(options.config, overrides=options.override)
            assert config.model.name == "dilated_style"
            assert tuple(config.data.preprocessing.target_size) == (64, 64)
        else:
            assert options.split == "validation"
            if script == "gradcam.py":
                assert set(options.classes) <= set(CLASS_NAMES)
            elif not options.inspect:
                assert options.tta and options.tune_thresholds
    assert scripts == [
        "examples/evaluate_dummy_model.py",
        "train.py",
        "posthoc.py",
        "posthoc.py",
        "gradcam.py",
    ]


@pytest.fixture
def posthoc():
    return runpy.run_path(str(ROOT / "scripts" / "posthoc.py"))


def test_inspect_flat_and_nested_checkpoints(posthoc, tmp_path, monkeypatch):
    run = tmp_path / "nested"
    run.mkdir()
    flat = [tmp_path / f"model {i}.pt" for i in range(6)]
    for path in [*flat, run / "best.pt", run / "last.pt"]:
        torch.save({"class_names": CLASS_NAMES, "model_state": {}, "epoch": 3}, path)
    argv = ["posthoc.py", "--inspect", "--checkpoints-dir", str(tmp_path)]
    for path in flat:
        argv.extend(["--checkpoint", str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    table = posthoc["run"](posthoc["parse_args"]())
    assert table.checkpoint.tolist() == [str(path) for path in [*flat, run / "best.pt"]]
    assert table.epoch.tolist() == [3] * 7


def test_inspect_rejects_reordered_classes(posthoc, tmp_path):
    path = tmp_path / "wrong.pt"
    torch.save({"class_names": CLASS_NAMES[::-1], "model_state": {}}, path)
    assert "ValueError" in posthoc["describe"](path)["error"]


@pytest.mark.parametrize("split", ["test", "both"])
def test_posthoc_requires_explicit_final_evaluation(
    posthoc, tmp_path, monkeypatch, split
):
    path = tmp_path / "model.pt"
    torch.save({"class_names": CLASS_NAMES, "model_state": {}}, path)
    monkeypatch.setattr(
        sys, "argv", ["posthoc.py", "--checkpoint", str(path), "--split", split]
    )
    with pytest.raises(SystemExit, match="--final-test-evaluation"):
        posthoc["run"](posthoc["parse_args"]())

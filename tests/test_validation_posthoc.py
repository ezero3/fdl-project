"""Regression checks with synthetic inputs only. No access to held-out wafers."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from fdl_project.constants import CLASS_NAMES, NUM_CLASSES
from fdl_project.data.augmentation import apply_dihedral
from fdl_project.data.preprocessing import DEFAULT_PREPROCESSING_CONFIG
from fdl_project.evaluation import load_class_weights, save_class_weights
from fdl_project.evaluation.postprocessing import paired_probabilities
from fdl_project.evaluation.validation import collect_blocks, compare_validation

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    namespace = runpy.run_path(str(SCRIPTS / "posthoc.py"))
    env = namespace["run"].__globals__
    path = tmp_path / "synthetic.pt"
    path.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "posthoc.py",
            "--checkpoint",
            str(path),
            "--output-root",
            str(tmp_path),
            "--split",
            "both",
            "--final-test-evaluation",
            "--tune-thresholds",
            "--tta",
        ],
    )
    monkeypatch.setitem(env, "describe", lambda p: {"checkpoint": str(p)})
    monkeypatch.setitem(env, "load_checkpoint", lambda p: {"config": {}})
    config = SimpleNamespace(data=SimpleNamespace(dataset_path=None))
    monkeypatch.setitem(env, "build_experiment_config", lambda c: config)
    monkeypatch.setitem(env, "load_wm811k_dataframe", lambda p: None)
    return env


@pytest.mark.parametrize(
    "failure", ["error", "absent", "missing", "corrupt", "nan", "zero"]
)
def test_failed_fit_never_reaches_test(sweep, tmp_path, failure):
    calls = []

    def fake_score(path, split, **kwargs):
        calls.append(split)
        weights = tmp_path / "weights.json"
        if failure == "error":
            raise ValueError("Fit failed")
        if failure == "absent":
            weights = None
        if failure == "corrupt":
            weights.write_text("{}")
        if failure in ("nan", "zero"):
            save_class_weights(
                np.full(NUM_CLASSES, np.nan if failure == "nan" else 0), weights
            )
        return {"macro_f1": 1.0, "ci_lower": 1.0, "ci_upper": 1.0}, weights

    sweep["score_one"] = fake_score
    with pytest.raises(SystemExit, match="evaluations failed"):
        sweep["main"]()
    assert calls == ["validation"]
    errors = pd.read_csv(tmp_path / "comparison.csv")
    assert errors.split.tolist() == ["validation"]
    assert errors.error.notna().all()


def test_only_validated_weights_are_reused(sweep, tmp_path):
    weights = save_class_weights(np.ones(NUM_CLASSES), tmp_path / "valid.json")
    calls = []

    def fake_score(path, split, **kwargs):
        calls.append((split, kwargs["tune_thresholds"], kwargs["class_weights_path"]))
        return {"macro_f1": 1.0, "ci_lower": 1.0, "ci_upper": 1.0}, weights

    sweep["score_one"] = fake_score
    sweep["run"](sweep["parse_args"]())
    assert calls == [("validation", True, None), ("test", False, weights)]


def test_test_only_tuning_refused(sweep):
    args = sweep["parse_args"]()
    args.split = "test"
    with pytest.raises(SystemExit, match="validation step"):
        sweep["run"](args)


def test_paired_probabilities_use_exactly_eight_passes():
    images = torch.arange(18, dtype=torch.float32).reshape(2, 1, 3, 3)
    calls = []

    def model(x):
        calls.append(x)
        return x.flatten(1)

    plain, tta = paired_probabilities(model, images)
    views = [apply_dihedral(images, k) for k in range(8)]
    independent = torch.stack([x.flatten(1).softmax(1) for x in views])
    assert len(calls) == 8
    torch.testing.assert_close(plain, independent[0])
    torch.testing.assert_close(tta, independent.mean(0))


def test_resume_after_interruption_verifies_inputs_and_reuses_completed_blocks(
    tmp_path,
):
    ids = np.arange(5)
    predictions = np.eye(NUM_CLASSES)[ids]
    calls = []

    def predict(start, stop):
        calls.append((start, stop))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return predictions[start:stop], predictions[start:stop]

    def collect(key="one", labels=ids):
        return collect_blocks(tmp_path, key, ids, labels, predict, block_size=3)

    with pytest.raises(RuntimeError, match="interrupted"):
        collect()
    plain, tta = collect()
    np.testing.assert_array_equal(plain, predictions)
    np.testing.assert_array_equal(tta, predictions)
    assert calls == [(0, 3), (3, 5), (3, 5)]
    with pytest.raises(ValueError, match="Incompatible"):
        collect("another")
    with pytest.raises(ValueError, match="labels"):
        collect(labels=ids[::-1])
    np.savez(
        tmp_path / "00000.npz",
        ids=ids[:3],
        truth=ids[:3],
        plain=predictions[:3],
        tta=np.zeros_like(predictions[:3]),
    )
    with pytest.raises(ValueError, match="probabilities"):
        collect()


def test_comparison_keeps_all_modes_and_class_order(tmp_path):
    labels = np.tile(np.arange(NUM_CLASSES), 3)
    probs = np.eye(NUM_CLASSES)[labels]
    scores = compare_validation(
        tmp_path, np.arange(len(labels)), labels, probs[:, ::-1], probs, resamples=8
    )
    assert scores["mode"].tolist() == ["plain", "tta", "tta_weighted"]
    assert scores.macro_f1.tolist() == pytest.approx([1 / NUM_CLASSES, 1, 1])
    for mode in scores["mode"]:
        matrix = pd.read_csv(tmp_path / mode / "confusion.csv", index_col=0)
        assert tuple(matrix.index) == tuple(matrix.columns) == CLASS_NAMES
        assert matrix.values.sum() == len(labels)
    assert list(tmp_path.rglob("class_weights.json")) == [
        tmp_path / "tta_weighted" / "class_weights.json"
    ]
    np.testing.assert_equal(
        load_class_weights(tmp_path / "tta_weighted/class_weights.json"),
        np.ones(NUM_CLASSES),
    )


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "validate_posthoc.py"))["main"].__globals__


def test_driver_only_uses_the_whole_validation_manifest(driver, tmp_path):
    rows = driver["validation_rows"](driver["SPLITS"])
    assert len(rows) == 34_591
    assert rows.split.unique().tolist() == ["validation"]
    np.save(tmp_path / "validation_indices.npy", rows.index.to_numpy()[:-1])
    rows.to_csv(tmp_path / "labeled_split_manifest.csv")
    with pytest.raises(ValueError, match="complete frozen"):
        driver["validation_rows"](tmp_path)


def test_driver_rejects_split_overrides(driver, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_posthoc.py",
            "--dataset",
            "fake",
            "--checkpoint",
            "fake.pt",
            "--split",
            "test",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        driver["main"]()
    assert exc.value.code == 2


def test_driver_restarts_without_repeating_inference(driver, tmp_path, monkeypatch):
    rows = pd.DataFrame({"failureType": CLASS_NAMES, "lotName": ["x"] * NUM_CLASSES})
    frame = rows.copy()
    frame["waferMap"] = [np.ones((4, 4), dtype=np.uint8)] * NUM_CLASSES
    config = SimpleNamespace(
        name="dummy",
        seed=86,
        data=SimpleNamespace(preprocessing=DEFAULT_PREPROCESSING_CONFIG),
    )
    calls = []

    class Model(torch.nn.Module):
        def forward(self, x):
            calls.append(len(x))
            return torch.zeros(len(x), NUM_CLASSES)

    placeholder = tmp_path / "dummy"
    placeholder.touch()
    driver["load_model"] = lambda p: (Model().eval(), config)
    driver["load_wm811k_dataframe"] = lambda p: frame
    driver["validation_rows"] = lambda d: rows
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_posthoc.py",
            "--dataset",
            str(placeholder),
            "--checkpoint",
            str(placeholder),
            "--output-root",
            str(tmp_path),
        ],
    )
    driver["main"]()
    driver["main"]()
    assert calls == [NUM_CLASSES] * 8
    assert len(list(tmp_path.rglob("comparison.csv"))) == 1

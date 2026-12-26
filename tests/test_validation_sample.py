"""Exercise the validation-only loader on controlled checkpoints and maps."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fdl_project.config.registry import build_model
from fdl_project.constants import CLASS_NAMES, class_encoding_metadata

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts" / "check_validation_sample.py"))


def checkpoint():
    return {
        **class_encoding_metadata(),
        "model_state": build_model("baseline_cnn").state_dict(),
        "config": {"name": "fixture", "model": {"name": "baseline_cnn"}},
        "random_state": {"numpy": np.random.get_state()},
    }


def test_balanced_rows_only_from_validation():
    rows = SCRIPT["sample_rows"]()
    valid = np.load(ROOT / "data/splits/validation_indices.npy", allow_pickle=False)
    assert rows.index.isin(valid).all()
    assert rows.index.is_unique and len(rows) == 36
    assert rows.failureType.value_counts().to_dict() == dict.fromkeys(CLASS_NAMES, 4)
    pd.testing.assert_frame_equal(rows, SCRIPT["sample_rows"]())


@pytest.mark.parametrize("error", ["permutation", "missing_weights"])
def test_incompatible_checkpoint_rejected(tmp_path, error):
    payload = checkpoint()
    if error == "permutation":
        payload["class_names"].reverse()
    else:
        payload["model_state"] = {}
    path = tmp_path / "incompatible.pt"
    torch.save(payload, path)
    with pytest.raises((ValueError, RuntimeError), match="class encoding|Missing key"):
        SCRIPT["load_model"](path)


def test_validation_inference_on_synthetic_maps(tmp_path):
    path = tmp_path / "synthetic.pt"
    torch.save(checkpoint(), path)
    model, config = SCRIPT["load_model"](path)
    assert not model.training
    rows = SCRIPT["sample_rows"]()
    frame = rows.copy()
    frame["waferMap"] = [np.ones((8, 8), dtype=np.uint8) for _ in range(len(rows))]
    logits = SCRIPT["predict_sample"](model, config, frame, rows, "cpu")
    assert logits.shape == (36, 9)
    assert torch.isfinite(logits).all()
    frame.loc[rows.index[0], "failureType"] = (
        "Center" if rows.failureType.iloc[0] != "Center" else "Loc"
    )
    with pytest.raises(ValueError, match="labels disagree"):
        SCRIPT["predict_sample"](model, config, frame, rows, "cpu")
    frame.loc[rows.index[0], "lotName"] = "wrong"
    with pytest.raises(ValueError, match="lots disagree"):
        SCRIPT["predict_sample"](model, config, frame, rows, "cpu")

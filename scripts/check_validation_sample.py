"""Check trusted project checkpoints on 36 validation maps without training or tuning.

Only use artifacts of verified provenance. The source DataFrame is a pickle.
The balanced sample checks compatibility and cannot estimate population metrics.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fdl_project.config.loader import build_experiment_config
from fdl_project.config.registry import build_model
from fdl_project.constants import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    validate_checkpoint_class_names,
)
from fdl_project.data.datasets import (
    WM811KDataset,
    load_split_indices,
    load_wm811k_dataframe,
)

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"


def sample_rows(splits=SPLITS):
    manifest = pd.read_csv(splits / "labeled_split_manifest.csv", index_col="row_index")
    valid = manifest[manifest.split == "validation"].sort_index()
    indices = load_split_indices(splits, "validation")
    if not valid.index.is_unique or not np.array_equal(valid.index, np.sort(indices)):
        raise ValueError("Validation index mismatch")
    sample = valid.groupby("failureType").head(4)
    if sample.failureType.value_counts().to_dict() != dict.fromkeys(CLASS_NAMES, 4):
        raise ValueError("Expected four validation rows per class")
    return sample


def load_model(path):
    # Project checkpoints include the NumPy MT19937 RNG state. Allow just its data types.
    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    ):
        payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    validate_checkpoint_class_names(payload["class_names"])
    if payload["class_to_index"] != CLASS_TO_INDEX or payload["num_classes"] != len(
        CLASS_NAMES
    ):
        raise ValueError("Checkpoint class encoding mismatch")
    config = build_experiment_config(payload["config"])
    kwargs = dict(config.model.kwargs)
    if config.model.name == "frozen_backbone_mlp":
        # The checkpoint already contains all encoder weights. Avoid ImageNet downloads.
        kwargs["pretrained"] = False
    model = build_model(config.model.name, **kwargs)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.eval(), config


@torch.inference_mode()
def predict_sample(model, config, frame, rows, device):
    if not np.array_equal(frame.loc[rows.index, "lotName"], rows.lotName):
        raise ValueError("Dataset lots disagree with the validation manifest")
    dataset = WM811KDataset(
        frame,
        rows.index.to_numpy(),
        split_name="validation",
        preprocessing_config=config.data.preprocessing,
    )
    expected = rows.failureType.map(CLASS_TO_INDEX).to_numpy()
    if not np.array_equal(dataset.target_indices, expected):
        raise ValueError("Dataset labels disagree with the validation manifest")
    model.to(device)
    batches = []
    for images, _, _ in DataLoader(dataset, batch_size=4, shuffle=False):
        logits = model(images.to(device))
        if (
            logits.shape != (len(images), len(CLASS_NAMES))
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Invalid classification logits")
        batches.append(logits.cpu())
    return torch.cat(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Trusted WM811K.pkl"
    )
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    rows = sample_rows()
    frame = load_wm811k_dataframe(args.dataset).loc[rows.index].copy()
    for path in args.checkpoint:
        started = perf_counter()
        model, config = load_model(path)
        logits = predict_sample(model, config, frame, rows, args.device)
        print(
            json.dumps(
                {
                    "run": config.name,
                    "model": config.model.kwargs.get("architecture", config.model.name),
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "pixels": config.data.preprocessing.target_size,
                    "encoding": config.data.preprocessing.encoding,
                    "device": args.device,
                    "validation_rows": len(logits),
                    "classes": logits.shape[1],
                    "seconds_including_model_load": round(perf_counter() - started, 3),
                }
            )
        )
        del model


if __name__ == "__main__":
    main()

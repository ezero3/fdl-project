"""Evaluate trusted checkpoints on validation only, with resumable probabilities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from check_validation_sample import SPLITS, load_model
from torch.utils.data import DataLoader, Subset

from fdl_project.constants import CLASS_NAMES, CLASS_TO_INDEX
from fdl_project.data.datasets import (
    WM811KDataset,
    load_split_indices,
    load_wm811k_dataframe,
)
from fdl_project.evaluation.postprocessing import paired_probabilities
from fdl_project.evaluation.validation import collect_blocks, compare_validation


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validation_rows(splits):
    ids = load_split_indices(splits, "validation")
    rows = pd.read_csv(splits / "labeled_split_manifest.csv", index_col="row_index")
    valid = rows[rows.split == "validation"]
    if len(ids) != 34_591 or not np.array_equal(np.sort(ids), np.sort(valid.index)):
        raise ValueError("Expected the complete frozen validation split")
    return valid.loc[ids]


@torch.inference_mode()
def evaluate(path, frame, rows, dataset_hash, args):
    model, config = load_model(path)
    ids = rows.index.to_numpy()
    truth = rows.failureType.map(CLASS_TO_INDEX).to_numpy()
    dataset = WM811KDataset(
        frame,
        ids,
        split_name="validation",
        preprocessing_config=config.data.preprocessing,
    )
    if not np.array_equal(truth, dataset.target_indices):
        raise ValueError("Validation labels disagree with the manifest")

    model.to(args.device)
    layout = torch.contiguous_format
    if args.device == "cuda":
        # Full-resolution dilated convolutions were much faster in NCHW.
        if config.model.name != "dilated_style":
            layout = torch.channels_last
        model.to(memory_format=layout)

    def predict(start, stop):
        print(f"{config.name} validation {start + 1}-{stop}/{len(ids)}", flush=True)
        parts = []
        subset = Subset(dataset, range(start, stop))
        for images, _, _ in DataLoader(
            subset, batch_size=args.batch_size, shuffle=False
        ):
            images = images.to(args.device)
            if args.device == "cuda":
                images = images.contiguous(memory_format=layout)
            parts.append(torch.stack(paired_probabilities(model, images)).cpu())
        return torch.cat(parts, dim=1).numpy()

    checkpoint_hash = digest(path)
    root = args.output_root / checkpoint_hash
    key = json.dumps(
        {
            "protocol": "validation-d4-v1",
            "run": config.name,
            "checkpoint": checkpoint_hash,
            "dataset": dataset_hash,
            "classes": CLASS_NAMES,
            "device": args.device,
            "layout": str(layout),
            "torch": torch.__version__,
            "batch_size": args.batch_size,
            "rows": hashlib.sha256(ids.tobytes() + truth.tobytes()).hexdigest(),
        },
        sort_keys=True,
    )
    plain, tta = collect_blocks(root / "blocks", key, ids, truth, predict)
    scores = compare_validation(root, ids, truth, plain, tta, seed=config.seed)
    print(config.name, root)
    print(scores.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Trusted WM811K.pkl"
    )
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/validation_posthoc")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    rows = validation_rows(SPLITS)
    dataset_hash = digest(args.dataset)
    frame = load_wm811k_dataframe(args.dataset).loc[rows.index].copy()
    if not np.array_equal(frame.lotName, rows.lotName):
        raise ValueError("Validation lots disagree with the manifest")
    for path in args.checkpoint:
        evaluate(path, frame, rows, dataset_hash, args)


if __name__ == "__main__":
    main()

"""Export a trusted wafer checkpoint for local, single-map browser checks."""

import argparse
import hashlib
from pathlib import Path

import torch
from check_validation_sample import load_model

from fdl_project.data.preprocessing import PreprocessingConfig


def export_model(checkpoint: Path, digest: str, output: Path):
    if output.suffix != ".onnx" or output.exists():
        raise ValueError("Provide a new .onnx output path")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest.lower():
            raise ValueError("Checkpoint SHA-256 mismatch")
    import onnx

    model, config = load_model(checkpoint)
    size = {"convnext_style": 128, "dilated_style": 64}.get(config.model.name)
    if not size or config.data.preprocessing != PreprocessingConfig(
        target_size=(size, size),
        geometry="letterbox",
        encoding="one_hot",
        normalization="none",
        allow_upscale=True,
    ):
        raise ValueError("Unsupported architecture or preprocessing")
    example = torch.zeros(1, 3, size, size)
    example[:, 0] = 1
    program = torch.onnx.export(
        model,
        (example,),
        input_names=["wafer"],
        output_names=["logits"],
        dynamo=True,
        opset_version=18,
        external_data=False,
    )
    proto = program.model_proto
    # Remove exporter stack traces and paths. Keep only the inference graph.
    for obj in (
        proto,
        proto.graph,
        *proto.graph.node,
        *proto.graph.initializer,
        *proto.graph.input,
        *proto.graph.output,
        *proto.graph.value_info,
    ):
        obj.ClearField("metadata_props")
        obj.ClearField("doc_string")
    if any(t.external_data for t in proto.graph.initializer):
        raise ValueError("Expected self-contained model")
    onnx.checker.check_model(proto, full_check=True)
    with output.open("xb") as stream:
        stream.write(proto.SerializeToString())
    print(f"{config.model.name} {size}px, {output.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_model(args.checkpoint, args.sha256, args.output)


if __name__ == "__main__":
    main()

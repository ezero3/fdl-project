"""The offline test suite does not require model weights or the ONNX extra."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("export_wafer_onnx").export_model


def test_digest_checked_before_deserialization(exporter, tmp_path):
    checkpoint = tmp_path / "input.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    output = tmp_path / "model.onnx"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        exporter(checkpoint, "0" * 64, output)
    assert not output.exists()


@pytest.mark.parametrize("filename", ["model.onnx", "model.pt"])
def test_refuse_overwrite_or_wrong_extension(exporter, tmp_path, filename):
    output = tmp_path / filename
    if filename.endswith(".onnx"):
        output.write_bytes(b"original")
    with pytest.raises(ValueError, match="new .onnx"):
        exporter(tmp_path / "missing.pt", "0" * 64, output)
    if output.exists():
        assert output.read_bytes() == b"original"

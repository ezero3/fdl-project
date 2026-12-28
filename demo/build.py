"""Build the static site from a verified validation bundle and runtime notices."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PUBLIC_FILES = (
    "index.html",
    "styles.css",
    "mark.svg",
    "social-preview.png",
    "app.mjs",
    "display.mjs",
    "inference.mjs",
    "_headers",
)
NOTICES = {
    "LICENSE": (
        "runtime-license.txt",
        "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
    ),
    "ThirdPartyNotices.txt": (
        "runtime-notices.txt",
        "143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3",
    ),
}
# Positions within the fixed, sorted validation sample. No source IDs in the site.
EXAMPLES = (
    (9, 45, 48),
    (31, 37, 54),
    (13, 27, 11),
    (34, 46, 42),
    (4, 43, 39),
    (50, 52, 59),
    (19, 49, 56),
    (5, 25, 55),
    (2, 23, 57),
)
MODELS = {"dil": 64, "conv": 128}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_examples(folder):
    maps = json.loads((folder / "maps.json").read_text())
    models = {}
    refs = {}
    for key, size in MODELS.items():
        with np.load(folder / f"{key}.npz", allow_pickle=False) as data:
            refs[key] = {
                k: data[k] for k in ("ids", "truth", "plain", "tta", "weights")
            }
        ref = refs[key]
        if len(ref["ids"]) != len(maps) or len(maps) != 60:
            raise ValueError("Unexpected validation sample")
        weights = ref["weights"]
        if weights.shape != (9,) or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Invalid multipliers")
        models[key] = {
            "size": size,
            "weights": weights.tolist(),
            "hash": digest(folder / f"{key}.onnx"),
        }
    if not np.array_equal(refs["conv"]["ids"], refs["dil"]["ids"]):
        raise ValueError("Model references use different samples")
    cases = []
    for label, group in enumerate(EXAMPLES):
        for index in group:
            case = {"label": label, "map": maps[index]}
            for key, ref in refs.items():
                if ref["truth"][index] != label:
                    raise ValueError("Unexpected validation label")
                case[key] = {}
                for mode in ("plain", "tta"):
                    probs = ref[mode][index]
                    if (
                        probs.shape != (9,)
                        or not np.isclose(probs.sum(), 1)
                        or not np.all((probs >= 0) & (probs <= 1))
                    ):
                        raise ValueError("Invalid reference probabilities")
                    case[key][mode] = probs.tolist()
            cases.append(case)
        for key in MODELS:
            correct = {ref.argmax() == label for ref in refs[key]["plain"][list(group)]}
            if correct != {True, False}:
                raise ValueError("Expected both correct and incorrect examples")
    return {"cases": cases, "models": models}


def build(inputs, packages, output, notices):
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("Keep the demo assets outside the repository")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty preview directory")
    checksums = {}
    for line in (inputs / "SHA256.txt").read_text(encoding="utf-8-sig").splitlines():
        checksum, name = line.split(maxsplit=1)
        checksums[name] = checksum
    for name in ("maps.json", "conv.npz", "dil.npz", "conv.onnx", "dil.onnx"):
        if digest(inputs / name) != checksums[name]:
            raise ValueError(f"Digest mismatch for {name}")
    samples = make_examples(inputs)
    files = {name: HERE / "src" / name for name in PUBLIC_FILES}
    files["dataset-license.txt"] = ROOT / "data/MIR-WM811K/license.txt"
    runtime = json.loads(
        (packages / "onnxruntime-web/package.json").read_text(encoding="utf-8")
    )
    if runtime["version"] != "1.31.1":
        raise ValueError("Check notices before changing ONNX Runtime")
    for name, (destination, expected) in NOTICES.items():
        if digest(notices / name) != expected:
            raise ValueError(f"Incorrect runtime notice: {name}")
        files[destination] = notices / name
    files["wafer.mjs"] = ROOT / "scripts/browser/wafer.mjs"
    for key in MODELS:
        files[f"{key}.onnx"] = inputs / f"{key}.onnx"
    ort = packages / "onnxruntime-web/dist"
    for name in (
        "ort.wasm.min.mjs",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    ):
        files[name] = ort / name
    for name, package, font in (
        ("sans", "@fontsource-variable/manrope", "manrope-latin-wght-normal.woff2"),
        ("mono", "@fontsource/ibm-plex-mono", "ibm-plex-mono-latin-500-normal.woff2"),
    ):
        files[f"{name}.woff2"] = packages / package / "files" / font
        files[f"{name}-license.txt"] = packages / package / "LICENSE"
    examples = json.dumps(samples, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    sizes = [len(examples), *(p.stat().st_size for p in files.values())]
    if len(sizes) > 20_000 or max(sizes) > 25 * 1024**2:
        raise ValueError("Static asset limits exceeded")
    if any(p.is_symlink() for p in files.values()):
        raise ValueError("Unexpected symbolic link")
    output.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        shutil.copyfile(source, output / name)
    (output / "examples.json").write_bytes(examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "packages", "output", "notices"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    build(args.inputs, args.packages, args.output, args.notices)

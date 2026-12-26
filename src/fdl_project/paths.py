"""Locate repository data for the preparation notebooks."""

from pathlib import Path


def find_repository_root(start: Path) -> Path:
    """Find this checkout from a kernel started anywhere inside it."""
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "data" / "MIR-WM811K"
        ).is_dir():
            return candidate
    raise FileNotFoundError("Repository root not found. Start Jupyter inside fdl-project.")

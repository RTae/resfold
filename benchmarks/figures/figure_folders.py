"""Shared repository and data paths; figures write directly to their requested output directory."""

from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
FIGURES = "benchmarks/figures/data/streamfold"


def figure_dir(out, name: str) -> Path:
    """Return the requested directory for either export of a figure."""
    return Path(out)

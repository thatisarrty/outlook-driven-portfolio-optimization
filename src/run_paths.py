"""Keep a downloaded research vintage separate from the published results."""

from pathlib import Path
import re

from .data_loader import ROOT


def run_output(name: str | None) -> Path:
    """Resolve the published output or a named, repository-local run directory."""
    if name is None:
        return ROOT / "output"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name):
        raise ValueError("Run names may contain letters, numbers, underscores, and hyphens.")
    directory = ROOT / "runs" / name
    output = directory / "output"
    if any(path.resolve() != path for path in (output, directory / "data", directory / "notebooks", directory / "README.md")):
        raise ValueError("Named runs require separate output, data and report paths.")
    return output


def run_data(output: Path) -> Path:
    """Locate the data cache belonging to the selected output directory."""
    return output.parent / "data"

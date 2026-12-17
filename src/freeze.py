"""Publish and validate immutable inputs for the 2026 holdout."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import pandas as pd

from .data_loader import ROOT, write_atomic
from .optimization import Mandate


def canonical(data: dict) -> bytes:
    """Canonical representation for reproducible checksums."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def equivalent(first, second) -> bool:
    """Allow only negligible platform rounding differences in numerical outputs."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(equivalent(first[key], second[key]) for key in first)
    if isinstance(first, float) and isinstance(second, float):
        return isclose(first, second, rel_tol=0, abs_tol=5e-12)
    return first == second


def freeze_portfolio(path: Path, payload: dict) -> str:
    """Create the artifact or verify that rerunning construction reproduces it."""
    checksum = sha256(canonical(payload)).hexdigest()
    if path.exists():
        existing = read_frozen(path)
        if existing["sha256"] != checksum and not equivalent(existing["portfolio"], payload):
            raise RuntimeError("Construction differs from the frozen portfolio. Archive it explicitly before creating a new freeze.")
        return existing["sha256"]
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps({"sha256": checksum, "portfolio": payload},
                                      indent=2, allow_nan=False).encode("utf-8"))
    return checksum


def read_frozen(path: Path) -> dict:
    """Require a checksummed freeze with a date boundary and feasible weights."""
    document = json.loads(path.read_text(encoding="utf-8"))
    artifact = document["portfolio"]
    if document["sha256"] != sha256(canonical(artifact)).hexdigest():
        raise ValueError("Frozen portfolio checksum mismatch")
    if artifact["cutoff"] != "2025-12-31" or artifact["forecast_end"] != "2026-12-31":
        raise ValueError("Unexpected frozen investment horizon")
    if pd.Timestamp(artifact["history_end"]) > pd.Timestamp(artifact["cutoff"]):
        raise ValueError("Frozen historical data contain post-cutoff dates")
    mandate = Mandate.from_config(artifact["constraints"])
    for allocation in artifact["weights"].values():
        mandate.validate(pd.Series(allocation).reindex(artifact["assets"]).to_numpy())
    return document


def input_hashes() -> dict:
    """Fingerprint ex-ante settings, research signatures and construction implementation."""
    files = [*sorted((ROOT / "config").glob("*.yaml")), *sorted((ROOT / "research").glob("*.psv")),
             ROOT / "research" / "source_register.csv", ROOT / "research" / "preliminary_portfolio.csv"]
    return {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files}

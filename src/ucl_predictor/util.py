"""Utilities shared across the ucl_predictor package."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]  # .../src
PROJECT_ROOT = PACKAGE_ROOT.parent  # repository root
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load project configuration from YAML."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(*parts: str) -> Path:
    """Resolve a path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)


def season_to_code(season: str) -> str:
    """Convert '2011-12' style season label to football-data code '1112'."""
    start, end = season.split("-")
    return start[-2:] + end[-2:]


def code_to_season(code: str) -> str:
    """Convert football-data code '1112' to '2011-12'."""
    return f"20{code[:2]}-{code[2:]}"  # '2425' -> '2024-25'


def season_range(first: str, last: str) -> list[str]:
    """Inclusive list of season labels from first to last ('2011-12' style)."""
    out = []
    y = int(first[:4])
    end_y = int(last[:4])
    while y <= end_y:
        out.append(f"{y}-{str(y + 1)[2:]}")
        y += 1
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


def read_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {"files": {}}
    with open(manifest_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_fd_csv(path: Path) -> pd.DataFrame:
    """Read a football-data.co.uk CSV (Windows-1252 encoded)."""
    return pd.read_csv(path, encoding="cp1252", low_memory=False)

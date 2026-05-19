"""Paths and configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"


def load_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, FIGURES_DIR / "presentation"):
        d.mkdir(parents=True, exist_ok=True)
    return cfg

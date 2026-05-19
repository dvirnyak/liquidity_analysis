"""
Load Kaggle L2 order book data (fast42 BTCUSDT).

Dataset: fast42/btcusdt-l2-order-book-binance-128-188
Manual zip: place archive.zip in project root (see config archive_zip).
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from liquidity_risk.config import RAW_DIR, ROOT, load_config
from liquidity_risk.data.l2_parser import l2_long_to_panel, read_l2_file

KAGGLE_DIR = RAW_DIR / "kaggle_l2"


def kaggle_dataset_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    slug = cfg["kaggle_dataset"].split("/")[-1]
    return KAGGLE_DIR / slug


def _archive_zip_path(cfg: dict) -> Path | None:
    name = cfg.get("archive_zip")
    if not name:
        return None
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / p
    return p if p.exists() else None


def extract_archive_zip(cfg: dict | None = None, force: bool = False) -> Path:
    """Unzip project archive.zip into data/raw/kaggle_l2/<slug>/."""
    cfg = cfg or load_config()
    dest = kaggle_dataset_dir(cfg)
    dest.mkdir(parents=True, exist_ok=True)

    if find_l2_files(dest) and not force:
        return dest

    zpath = _archive_zip_path(cfg)
    if zpath is None:
        return dest

    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    return dest


def download_kaggle_l2(cfg: dict | None = None, force: bool = False) -> Path:
    """Use archive.zip, or Kaggle CLI if no local files."""
    cfg = cfg or load_config()
    dest = extract_archive_zip(cfg, force=force)

    if find_l2_files(dest) and not force:
        return dest

    dataset = cfg["kaggle_dataset"]
    cmd = ["kaggle", "datasets", "download", "-d", dataset, "-p", str(dest), "--unzip"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        zpath = _archive_zip_path(cfg)
        raise RuntimeError(
            f"No L2 CSV files in {dest}.\n"
            f"Place Kaggle zip at {zpath or ROOT / 'archive.zip'} or run: kaggle auth login"
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Kaggle download failed. Put archive.zip in project root.\n{e.stderr}"
        ) from e

    for z in dest.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        z.unlink(missing_ok=True)
    return dest


def find_l2_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.rglob("*.parquet")) + sorted(data_dir.rglob("*.csv"))
    return [f for f in files if f.is_file() and f.stat().st_size > 0]


def load_kaggle_l2_panel(cfg: dict | None = None) -> pd.DataFrame:
    """Parse all L2 CSV/Parquet files into one panel."""
    cfg = cfg or load_config()
    data_dir = extract_archive_zip(cfg)
    if not find_l2_files(data_dir):
        data_dir = download_kaggle_l2(cfg)

    files = find_l2_files(data_dir)
    if not files:
        raise FileNotFoundError(
            f"No L2 files under {data_dir}. Unzip archive.zip to project root."
        )

    max_files = cfg.get("max_l2_files")
    if max_files:
        files = files[: int(max_files)]

    top_k = cfg.get("top_k_depth", 5)
    max_levels = cfg.get("l2_levels", 25)
    chunks = []

    for path in tqdm(files, desc="Parsing L2 snapshots"):
        long_df = read_l2_file(path)
        panel = l2_long_to_panel(long_df, top_k=top_k, max_levels=max_levels)
        chunks.append(panel)

    panel = pd.concat(chunks, ignore_index=True)
    panel = panel.sort_values("timestamp").drop_duplicates("timestamp")
    return panel.reset_index(drop=True)

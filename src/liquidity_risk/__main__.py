"""CLI: python -m liquidity_risk [prepare|run|figures]"""

from __future__ import annotations

import argparse
import sys

from liquidity_risk.config import FIGURES_DIR, TABLES_DIR, load_config
from liquidity_risk.data.download import prepare_dataset
from liquidity_risk.pipeline import load_panel, run_experiments
from liquidity_risk.plotting.hypothesis_figures import plot_all_hypotheses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liquidity risk research pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare", help="Build L2 panel from archive.zip / Kaggle CSVs")
    p_run = sub.add_parser("run", help="Run experiments H1–H3 (+ optional VaR)")
    p_run.add_argument("--rebuild", action="store_true", help="Re-parse raw L2 first")
    p_run.add_argument("--no-var", action="store_true")
    p_run.add_argument("--no-figures", action="store_true")

    sub.add_parser("figures", help="Regenerate presentation figures only")

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.cmd == "prepare":
        prepare_dataset()
        load_panel(rebuild=False)
        return 0

    if args.cmd == "figures":
        df = load_panel()
        plot_all_hypotheses(df, cfg)
        print(f"Figures → {FIGURES_DIR / 'presentation'}")
        return 0

    results = run_experiments(
        load_panel(rebuild=args.rebuild),
        cfg,
        include_var=cfg.get("run_var", True) and not args.no_var,
        include_figures=not args.no_figures,
    )
    print(f"Panel: {results['panel_rows']} snapshots")
    print(f"Tables  → {TABLES_DIR}")
    print(f"Figures → {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

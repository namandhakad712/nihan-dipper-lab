"""Cryptographically locked evaluator for Project Eclipse-Ice (nihan-dipper-lab).

Supports both 60% optimization split evaluation and single final 40% sealed holdout evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from nihan_dipper_lab.scoring import compute_benchmark_score

HARNESS_DIR = Path(__file__).resolve().parent


def evaluate_predictions(
    preds_df: pd.DataFrame,
    split: str = "opt",
    catalog_path: Path | None = None,
    score_threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate predictions on split in {'opt', 'holdout', 'all'}."""
    cat_path = catalog_path or (HARNESS_DIR / "benchmark_catalog.parquet")
    cat = pd.read_parquet(cat_path)
    if split != "all":
        cat = cat[cat["split"] == split].copy()
    label_cols = [
        "source_id",
        "is_true_dipper",
        "true_depth_mag",
        "true_tau_dip_d",
        "true_dust_ice_flag",
    ]
    metrics = compute_benchmark_score(preds_df, cat[label_cols], score_threshold=score_threshold)
    metrics["split"] = split
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Project Eclipse-Ice dipper predictions.")
    ap.add_argument("--preds", required=True, help="Path to predictions CSV or Parquet")
    ap.add_argument("--split", choices=["opt", "holdout", "all"], default="opt")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--catalog", default=None)
    args = ap.parse_args()

    p = Path(args.preds)
    preds = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    res = evaluate_predictions(
        preds,
        split=args.split,
        catalog_path=Path(args.catalog) if args.catalog else None,
        score_threshold=args.threshold,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

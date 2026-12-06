"""CLI entrypoint to evaluate saved validation/test forecasts and inspect comparison tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.evaluation.metrics import compute_all_metrics
from energicore.forecasting.forecasting_pipeline import load_forecasting_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved EnergiCore Phase 2 forecasts from data/predictions/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to forecasting YAML config.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_forecasting_config(config_path=args.config, project_root=PROJECT_ROOT)
    pred_dir = PROJECT_ROOT / cfg["paths"]["predictions_dir"]
    unit = cfg["data"]["target_unit"]

    rows = []
    for split_name, fname in [("validation", "validation_forecasts.parquet"), ("test", "test_forecasts.parquet")]:
        fpath = pred_dir / fname
        if not fpath.exists():
            continue
        df = pd.read_parquet(fpath)
        for model_name, grp in df.groupby("model_name"):
            m = compute_all_metrics(grp["actual_demand"], grp["predicted_demand"], unit=unit)
            rows.append({"model_name": model_name, "split": split_name, **m})

    if not rows:
        print("No saved forecast files found in data/predictions/. Run scripts/run_forecasting.py first.")
        return 1

    out_df = pd.DataFrame(rows).sort_values(["split", "mae"])
    print(out_df.to_string(index=False))

    reg_path = PROJECT_ROOT / cfg["paths"]["metadata_dir"] / "model_registry.json"
    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        print(f"\nSelected validation model: {reg.get('selected_validation_model')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

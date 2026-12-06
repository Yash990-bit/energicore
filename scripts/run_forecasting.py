"""CLI entrypoint for training and backtesting EnergiCore Phase 2 forecasting models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.forecasting.forecasting_pipeline import run_forecasting_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EnergiCore Phase 2 forecasting experiments and backtesting."
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        choices=["baseline", "lightgbm", "timesfm", "all"],
        help="Which model group to train/evaluate (default: all).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to forecasting YAML config (defaults to configs/forecasting_config.yaml).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = run_forecasting_pipeline(
        models_selector=args.models,
        config_path=args.config,
        project_root=PROJECT_ROOT,
    )
    print(f"Selected model (validation): {out['selected_model']}")
    print(f"TimesFM status: {out['timesfm_status']}")
    print(out["comparison_df"][["model_name", "split", "mae", "rmse", "wape_pct", "n_samples"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

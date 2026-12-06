"""CLI entrypoint to generate a validated 24-hour forecast using the saved EnergiCore model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.forecasting_pipeline import load_forecasting_config
from energicore.forecasting.prediction import generate_forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a 24-hour electricity demand forecast from historical data."
    )
    parser.add_argument("--horizon", type=int, default=24, help="Forecast horizon in hours (1..24).")
    parser.add_argument(
        "--origin",
        type=str,
        default=None,
        help="Optional origin timestamp (ISO format). Defaults to latest timestamp in dataset.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lightgbm_direct",
        help="Model name to use (default: lightgbm_direct).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional CSV path to write the generated forecast.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to forecasting YAML config.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_forecasting_config(config_path=args.config, project_root=PROJECT_ROOT)
    df = pd.read_parquet(PROJECT_ROOT / cfg["data"]["target_path"])
    feat_cfg = FeatureConfig(
        lags=tuple(cfg["features"]["lags"]),
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(cfg["features"]["rolling_stats"]),
        include_cyclical=bool(cfg["features"]["calendar"]["include_cyclical"]),
        include_annual_cyclical=bool(cfg["features"]["calendar"]["include_annual_cyclical"]),
    )
    fc = generate_forecast(
        history_df=df,
        origin_timestamp=args.origin,
        horizon=args.horizon,
        model_name=args.model,
        models_dir=PROJECT_ROOT / cfg["paths"]["models_dir"],
        feature_config=feat_cfg,
        timestamp_column=cfg["data"]["timestamp_column"],
        target_column=cfg["data"]["target_column"],
        target_unit=cfg["data"]["target_unit"],
    )
    print(fc.to_string(index=False))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fc.to_csv(out_path, index=False)
        print(f"Saved forecast to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

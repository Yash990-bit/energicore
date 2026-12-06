"""CLI to generate a 24h weather-aware forecast with explicit demand-only fallback."""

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
from energicore.forecasting.weather_prediction import generate_weather_aware_forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a 24-hour weather-aware electricity demand forecast (with fallback)."
    )
    parser.add_argument("--horizon", type=int, default=24, help="Forecast horizon in hours.")
    parser.add_argument("--origin", type=str, default=None, help="Origin timestamp (ISO).")
    parser.add_argument("--no-fallback", action="store_true", help="Fail instead of falling back.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_forecasting_config(project_root=PROJECT_ROOT)
    df = pd.read_parquet(PROJECT_ROOT / cfg["data"]["target_path"])
    feat_cfg = FeatureConfig(
        lags=tuple(cfg["features"]["lags"]),
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(cfg["features"]["rolling_stats"]),
        include_cyclical=bool(cfg["features"]["calendar"]["include_cyclical"]),
        include_annual_cyclical=bool(cfg["features"]["calendar"]["include_annual_cyclical"]),
    )
    fc = generate_weather_aware_forecast(
        demand_history_df=df,
        origin_timestamp=args.origin,
        horizon=args.horizon,
        models_dir=PROJECT_ROOT / cfg["paths"]["models_dir"],
        feature_config=feat_cfg,
        allow_fallback=not args.no_fallback,
        project_root=PROJECT_ROOT,
        timestamp_column=cfg["data"]["timestamp_column"],
        target_column=cfg["data"]["target_column"],
        target_unit=cfg["data"]["target_unit"],
    )
    print(fc[["forecast_origin", "target_timestamp", "horizon", "predicted_demand", "model_name", "experiment_type", "fallback_used"]].head(5).to_string(index=False))
    print(f"... ({len(fc)} rows total, fallback_used={bool(fc['fallback_used'].iloc[0])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

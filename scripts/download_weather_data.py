"""CLI to download weather data via Open-Meteo (requires configured coordinates)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.weather.weather_pipeline import run_weather_ingestion
from energicore.weather.weather_schema import WeatherDataProduct


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download weather data from Open-Meteo for EnergiCore Phase 3."
    )
    parser.add_argument(
        "--product",
        required=True,
        choices=["historical", "historical-forecast", "live-forecast"],
        help="Weather data product to download.",
    )
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD start date.")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD end date.")
    parser.add_argument("--forecast-days", type=int, default=2, help="Forecast days for live-forecast.")
    parser.add_argument("--config", type=str, default=None, help="Path to weather_config.yaml.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    product_map = {
        "historical": WeatherDataProduct.HISTORICAL_REANALYSIS,
        "historical-forecast": WeatherDataProduct.HISTORICAL_FORECAST,
        "live-forecast": WeatherDataProduct.LIVE_FORECAST,
    }
    try:
        df, out_path = run_weather_ingestion(
            product=product_map[args.product],
            start_date=args.start_date,
            end_date=args.end_date,
            forecast_days=args.forecast_days,
            config_path=args.config,
            project_root=PROJECT_ROOT,
        )
        print(f"Downloaded and processed {len(df)} weather rows -> {out_path}")
        return 0
    except ValueError as exc:
        print(f"Weather download blocked by configuration/validation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

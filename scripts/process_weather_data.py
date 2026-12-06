"""CLI to validate and inspect processed weather Parquet datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.weather.weather_pipeline import load_weather_config
from energicore.weather.weather_validation import validate_weather_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate processed weather Parquet files.")
    parser.add_argument("--input", type=str, default=None, help="Path to processed weather Parquet.")
    parser.add_argument("--config", type=str, default=None, help="Path to weather_config.yaml.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_weather_config(config_path=args.config, project_root=PROJECT_ROOT)
    proc_dir = PROJECT_ROOT / cfg["storage"]["processed_path"]

    files = [Path(args.input)] if args.input else sorted(proc_dir.glob("*.parquet"))
    if not files:
        print(
            "No processed weather Parquet files found. Location coordinates are currently unset "
            "or weather ingestion has not been run."
        )
        return 0

    for f in files:
        df = pd.read_parquet(f)
        rep = validate_weather_df(df)
        out_json = PROJECT_ROOT / "reports" / "weather" / "weather_data_quality.json"
        rep.save(out_json)
        print(f"{f.name}: status={rep.overall_status.value}, rows={len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

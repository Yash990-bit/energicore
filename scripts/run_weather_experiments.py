"""CLI to run Phase 3 weather-aware forecasting experiments (oracle / forecast-vintage)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.weather.weather_pipeline import load_weather_config, location_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EnergiCore Phase 3 weather-aware forecasting experiments."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["oracle", "forecast-vintage"],
        help="Experiment track to run.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to weather_config.yaml.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_weather_config(config_path=args.config, project_root=PROJECT_ROOT)
    try:
        loc = location_from_config(cfg)
    except ValueError as exc:
        report_dir = PROJECT_ROOT / "reports" / "weather_experiments"
        report_dir.mkdir(parents=True, exist_ok=True)
        status_file = report_dir / f"{args.experiment}_status.json"
        status_file.write_text(
            json.dumps(
                {
                    "experiment": args.experiment,
                    "status": "BLOCKED",
                    "reason": str(exc),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Experiment '{args.experiment}' BLOCKED: {exc}")
        print(f"Recorded status at {status_file}")
        return 1

    if args.experiment == "forecast-vintage":
        print(
            f"Location {loc.location_id} configured, but UCI ElectricityLoadDiagrams20112014 "
            "(2011–2014) does not overlap Open-Meteo Historical Forecast API (~2021+)."
        )
        return 1

    print(f"Location {loc.location_id} ready for oracle experiment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

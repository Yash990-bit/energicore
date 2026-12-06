"""CLI to inspect saved Phase 3 weather experiment results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and summarize Phase 3 weather experiments.")
    return parser.parse_args()


def main() -> int:
    parse_args()
    exp_dir = PROJECT_ROOT / "reports" / "weather_experiments"
    if not exp_dir.exists():
        print("No weather experiment reports found in reports/weather_experiments/.")
        return 0
    for f in sorted(exp_dir.glob("*.json")):
        print(f"=== {f.name} ===")
        print(json.dumps(json.loads(f.read_text(encoding="utf-8")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

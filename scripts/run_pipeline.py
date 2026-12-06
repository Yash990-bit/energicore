"""CLI entrypoint for running the EnergiCore Phase 1 data engineering pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.data.pipeline import run_phase1_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the EnergiCore Phase 1 data engineering pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (defaults to configs/data_config.yaml).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading and require valid existing raw archive.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading the archive even if a valid local copy exists.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Force re-extraction and full downstream recomputation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = run_phase1_pipeline(
        config_path=args.config,
        project_root=PROJECT_ROOT,
        force_download=args.force_download,
        skip_download=args.skip_download,
        force_rerun=args.force_rerun,
    )
    print(f"Pipeline finished with validation_status={outputs.validation_status}")
    print(f"Generated {outputs.total_tidy_rows:,} tidy hourly rows across {outputs.total_hours:,} hours.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

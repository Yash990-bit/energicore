"""Acquire, validate, and generate manifests for Phase 7 external datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.data.external.registry import (
    get_external_adapter,
    load_external_datasets_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire and validate Phase 7 external datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Dataset IDs from configs/external_datasets.yaml (default: all configured).",
    )
    parser.add_argument("--force-download", action="store_true", help="Re-download raw files.")
    args = parser.parse_args()

    cfg = load_external_datasets_config(project_root=PROJECT_ROOT)
    selected = args.datasets or list(cfg.keys())

    raw_dir = PROJECT_ROOT / "data" / "external" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "external" / "processed"
    manifests_dir = PROJECT_ROOT / "reports" / "phase_7" / "dataset_manifests"
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for ds_id in selected:
        adapter = get_external_adapter(ds_id, project_root=PROJECT_ROOT)
        raw_paths = adapter.acquire(raw_dir=raw_dir, force=args.force_download)
        canonical_df, manifest = adapter.load_canonical(raw_paths)

        out_parquet = processed_dir / f"{ds_id}.parquet"
        canonical_df.to_parquet(out_parquet, index=False)
        manifest_path = manifests_dir / f"{ds_id}_manifest.json"
        manifest.save(manifest_path)

        summary[ds_id] = {
            "status": "SUCCESS",
            "series_id": manifest.series_id,
            "n_observations": manifest.n_observations,
            "n_finite_observations": manifest.n_finite_observations,
            "missing_value_count": manifest.missing_value_count,
            "observation_start": manifest.observation_start,
            "observation_end": manifest.observation_end,
            "unit": manifest.measurement_unit,
            "license": manifest.license,
            "checksum_sha256": manifest.checksum_sha256,
            "manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
        }
        print(
            f"[{ds_id}] rows={manifest.n_observations} finite={manifest.n_finite_observations} "
            f"missing={manifest.missing_value_count} range={manifest.observation_start}..{manifest.observation_end}"
        )

    summary_path = PROJECT_ROOT / "reports" / "phase_7" / "external_dataset_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"datasets": summary}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

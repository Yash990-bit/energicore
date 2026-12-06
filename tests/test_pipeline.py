"""End-to-end integration tests for the Phase 1 pipeline using a synthetic ZIP fixture."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from energicore.data.pipeline import run_phase1_pipeline


def _create_synthetic_project(tmp_path: Path, n_hours: int = 40, n_consumers: int = 3) -> Path:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)

    # Create synthetic 15-min UCI-formatted text file (semicolon + decimal comma)
    n_rows = n_hours * 4
    ts = pd.date_range("2011-01-01 00:15:00", periods=n_rows, freq="15min")
    rng = np.random.default_rng(123)

    lines = ['"";' + ";".join(f'"MT_{i:03d}"' for i in range(1, n_consumers + 1))]
    for r_idx, t in enumerate(ts):
        vals = []
        for c_idx in range(n_consumers):
            if c_idx == 1 and r_idx < 8:
                val_str = "0"
            else:
                val = 10.0 + c_idx * 5.0 + float(rng.normal(0, 0.5))
                val_str = f"{val:.2f}".replace(".", ",")
            vals.append(val_str)
        lines.append(f'"{t.strftime("%Y-%m-%d %H:%M:%S")}";' + ";".join(vals))

    zip_path = raw_dir / "LD2011_2014.txt.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("LD2011_2014.txt", "\n".join(lines))

    cfg = {
        "dataset": {
            "name": "SyntheticElectricity",
            "source_page": "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
            "download_url": "https://example.com/LD2011_2014.txt.zip",
            "archive_filename": "LD2011_2014.txt.zip",
            "extracted_filename": "LD2011_2014.txt",
            "license": "CC BY 4.0",
            "expected_consumers": n_consumers,
            "expected_frequency": "15min",
            "documented_unit": "kW",
            "delimiter": ";",
            "decimal": ",",
            "timestamp_column": "timestamp",
        },
        "paths": {
            "raw_dir": "data/raw",
            "interim_dir": "data/interim",
            "processed_dir": "data/processed",
            "reports_dir": "reports",
            "figures_dir": "reports/figures",
            "data_quality_dir": "reports/data_quality",
            "dataset_summary_dir": "reports/dataset_summary",
        },
        "download": {"timeout_seconds": 10, "chunk_size_bytes": 65536, "min_expected_bytes": 10},
        "ingestion": {"timezone": "Europe/Lisbon", "parse_dates": True},
        "cleaning": {
            "missing_data_policy": "preserve_with_flags",
            "handle_infinities": "replace_with_nan",
            "flag_leading_zeros": True,
            "outlier_detection": {
                "enabled": True,
                "iqr_multiplier": 3.0,
                "rolling_window_steps": 24,
                "rolling_z_threshold": 5.0,
            },
        },
        "aggregation": {
            "target_frequency": "1h",
            "expected_obs_per_hour": 4,
            "method": "mean",
            "output_unit": "kWh",
            "min_obs_for_complete": 4,
            "save_wide_format": False,
            "output_format": "parquet",
        },
        "splitting": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "logging": {"level": "INFO", "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"},
    }
    (cfg_dir / "data_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path


def test_end_to_end_pipeline_on_synthetic_fixture(tmp_path: Path) -> None:
    proj = _create_synthetic_project(tmp_path, n_hours=40, n_consumers=3)
    out1 = run_phase1_pipeline(project_root=proj, skip_download=True)

    assert out1.total_hours == 40
    assert out1.total_tidy_rows == 120
    for path in out1.output_paths.values():
        assert path.exists()
        assert path.stat().st_size > 0

    dq = json.loads(out1.output_paths["data_quality_report_json"].read_text())
    assert dq["dataset_metrics"]["total_records"] == 160
    assert dq["dataset_metrics"]["total_consumers"] == 3
    assert dq["splits"]["temporal_leakage_verified"] is True

    # Repeated execution consistency
    out2 = run_phase1_pipeline(project_root=proj, skip_download=True)
    assert out2.total_tidy_rows == out1.total_tidy_rows
    assert out2.validation_status == out1.validation_status


def test_pipeline_fails_on_missing_archive(tmp_path: Path) -> None:
    proj = _create_synthetic_project(tmp_path, n_hours=12, n_consumers=2)
    (proj / "data" / "raw" / "LD2011_2014.txt.zip").unlink()
    with pytest.raises(FileNotFoundError):
        run_phase1_pipeline(project_root=proj, skip_download=True)

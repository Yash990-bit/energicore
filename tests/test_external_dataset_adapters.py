"""Tests for external dataset adapters (OPSD, EIA-930), registry, and manifest generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from energicore.data.external.base import CANONICAL_COLUMNS
from energicore.data.external.eia930 import EIA930Adapter
from energicore.data.external.opsd import OPSDAdapter
from energicore.data.external.registry import get_external_adapter, load_external_datasets_config


def test_registry_loads_configured_adapters() -> None:
    cfg = load_external_datasets_config()
    assert "opsd_de_load" in cfg
    assert "eia930_erco_load" in cfg

    opsd = get_external_adapter("opsd_de_load")
    assert isinstance(opsd, OPSDAdapter)

    eia = get_external_adapter("eia930_erco_load")
    assert isinstance(eia, EIA930Adapter)

    with pytest.raises(KeyError):
        get_external_adapter("nonexistent_dataset")


def test_opsd_adapter_canonical_dst_and_manifest(tmp_path: Path) -> None:
    csv_path = tmp_path / "opsd_sample.csv"
    # Includes leading NaN, DST spring-forward (23h day 2020-03-29), and normal hours
    rows = [
        ("2020-03-28T22:00:00Z", "2020-03-28T23:00:00+0100", None),
        ("2020-03-28T23:00:00Z", "2020-03-29T00:00:00+0100", 42000.0),
        ("2020-03-29T00:00:00Z", "2020-03-29T01:00:00+0100", 41000.0),
        ("2020-03-29T01:00:00Z", "2020-03-29T03:00:00+0200", 40500.0),
        ("2020-03-29T02:00:00Z", "2020-03-29T04:00:00+0200", 40000.0),
    ]
    pd.DataFrame(
        rows,
        columns=["utc_timestamp", "cet_cest_timestamp", "DE_load_actual_entsoe_transparency"],
    ).to_csv(csv_path, index=False)

    adapter = get_external_adapter("opsd_de_load")
    canonical, manifest = adapter.load_canonical([csv_path])

    assert list(canonical.columns) == CANONICAL_COLUMNS
    assert len(canonical) == 4  # leading NaN trimmed
    assert (canonical["unit"] == "MW").all()
    assert (canonical["frequency"] == "1h").all()
    assert manifest.checksum_sha256 is not None
    assert len(manifest.checksum_sha256) == 64
    assert manifest.n_observations == 4
    assert manifest.n_finite_observations == 4

    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["dataset_id"] == "opsd_de_load"
    assert loaded["license"] == "CC-BY-4.0"


def test_eia930_adapter_handles_hour_25_and_commas(tmp_path: Path) -> None:
    csv_path = tmp_path / "EIA930_BALANCE_SAMPLE.csv"
    pd.DataFrame(
        [
            {
                "Balancing Authority": "ERCO",
                "Hour Number": 1,
                "UTC Time at End of Hour": "11/05/2023 06:00:00 AM",
                "Demand (MW)": "42,500",
            },
            {
                "Balancing Authority": "ERCO",
                "Hour Number": 2,
                "UTC Time at End of Hour": "11/05/2023 07:00:00 AM",
                "Demand (MW)": "41,800",
            },
            {
                "Balancing Authority": "ERCO",
                "Hour Number": 25,
                "UTC Time at End of Hour": "11/05/2023 08:00:00 AM",
                "Demand (MW)": "41,200",
            },
            {
                "Balancing Authority": "PJM",
                "Hour Number": 1,
                "UTC Time at End of Hour": "11/05/2023 06:00:00 AM",
                "Demand (MW)": "80,000",
            },
        ]
    ).to_csv(csv_path, index=False)

    adapter = get_external_adapter("eia930_erco_load")
    canonical, manifest = adapter.load_canonical([csv_path])

    assert list(canonical.columns) == CANONICAL_COLUMNS
    assert len(canonical) == 3
    assert (canonical["series_id"] == "ERCO").all()
    assert canonical["demand"].tolist() == [42500.0, 41800.0, 41200.0]
    assert manifest.notes["dst_fallback_hour_25_rows"] == 1
    assert manifest.checksum_sha256 is not None

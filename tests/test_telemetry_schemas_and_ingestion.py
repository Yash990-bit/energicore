"""Tests for Phase 9.1-9.3 telemetry schemas, validation, alignment, DST, and adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energicore.telemetry.adapters.csv_adapter import CSVTelemetryAdapter
from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter
from energicore.telemetry.schemas import (
    CoolingTelemetry,
    FacilityTelemetry,
    GridContextTelemetry,
    ITTelemetry,
)
from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps
from energicore.telemetry.validators import validate_telemetry_dataframe


def test_typed_telemetry_schemas_validate_and_reject_invalid() -> None:
    it = ITTelemetry(
        timestamp="2025-01-01T00:00:00Z",
        facility_id="DC_1",
        source="sensor",
        cpu_utilization=65.0,
        gpu_utilization=80.0,
        active_jobs=42,
        it_power_kw=1500.0,
    )
    assert it.power_unit == "kW"

    cool = CoolingTelemetry(
        timestamp="2025-01-01T00:00:00Z",
        facility_id="DC_1",
        source="sensor",
        ambient_temperature_c=22.5,
        humidity_percent=48.0,
        cooling_power_kw=350.0,
    )
    assert cool.cooling_power_kw == 350.0

    fac = FacilityTelemetry(
        timestamp="2025-01-01T00:00:00Z",
        facility_id="DC_1",
        source="meter",
        facility_power_kw=1850.0,
        pue=1.23,
    )
    assert fac.pue == 1.23

    grid = GridContextTelemetry(
        timestamp="2025-01-01T00:00:00Z",
        region="DE",
        source="opsd",
        grid_load_mw=55000.0,
    )
    assert grid.load_unit == "MW"

    with pytest.raises(ValueError):
        ITTelemetry(timestamp="2025-01-01T00:00:00Z", facility_id="DC_1", source="s", it_power_kw=-10.0)
    with pytest.raises(ValueError):
        FacilityTelemetry(timestamp="2025-01-01T00:00:00Z", facility_id="DC_1", source="s", facility_power_kw=100.0, pue=0.8)


def test_strict_vs_permissive_validation_and_unit_multi_facility_guards() -> None:
    df = pd.DataFrame(
        {
            "timestamp": ["2025-01-01T00:00:00Z", "bad_ts", "2025-01-01T02:00:00Z"],
            "facility_id": ["DC_1", "DC_1", "DC_1"],
            "facility_power_kw": [1000.0, 1100.0, -50.0],
        }
    )

    with pytest.raises(ValueError):
        validate_telemetry_dataframe(df, declared_power_unit="kW", mode="strict")

    accepted, rejected, warnings, errors = validate_telemetry_dataframe(
        df, declared_power_unit="kW", mode="permissive"
    )
    assert len(accepted) == 1
    assert len(rejected) == 2
    assert len(warnings) == 1
    assert len(errors) >= 2

    # Unit mismatch & missing declared unit
    with pytest.raises(ValueError, match="explicitly declared"):
        validate_telemetry_dataframe(df.iloc[:1], declared_power_unit=None)
    with pytest.raises(ValueError, match="Unit mismatch"):
        validate_telemetry_dataframe(df.iloc[:1], declared_power_unit="MW", expected_power_unit="kW")

    # Multi-facility merge blocked by default
    multi = pd.DataFrame(
        {
            "timestamp": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
            "facility_id": ["DC_1", "DC_2"],
            "facility_power_kw": [1000.0, 2000.0],
        }
    )
    with pytest.raises(ValueError, match="facility_ids"):
        validate_telemetry_dataframe(multi, declared_power_unit="kW")


def test_timestamp_alignment_dst_duplicates_gaps_and_unsupported_freq() -> None:
    # Out-of-order + duplicate + gap + DST spring-forward in Europe/Berlin
    df = pd.DataFrame(
        {
            "timestamp": [
                "2025-03-30 03:00:00",  # CEST (UTC 01:00)
                "2025-03-30 00:00:00",  # CET (UTC 23:00)
                "2025-03-30 00:00:00",  # duplicate
                "2025-03-30 01:00:00",  # CET (UTC 00:00)
                # 04:00 CEST (UTC 02:00) missing!
                "2025-03-30 05:00:00",  # CEST (UTC 03:00)
            ],
            "facility_power_kw": [1100.0, 1000.0, 9999.0, 1050.0, 1200.0],
        }
    )
    aligned, q = align_telemetry_timestamps(
        df,
        facility_id="DC_BER",
        source_timezone="Europe/Berlin",
        target_frequency="1h",
    )
    assert q.out_of_order_input is True
    assert q.duplicate_timestamps_resolved == 1
    assert q.n_missing_intervals == 1
    assert q.imputation_applied is False
    assert aligned["is_observed"].sum() == 4
    assert len(aligned) == 5

    with pytest.raises(ValueError, match="Unsupported frequency"):
        align_telemetry_timestamps(df, facility_id="DC_BER", target_frequency="3min")


def test_csv_and_synthetic_adapters(tmp_path: Path) -> None:
    syn = SyntheticTelemetryAdapter()
    syn_df, syn_ing, syn_q = syn.generate(periods=48, frequency="1h", seed=42)
    assert syn_ing.is_synthetic is True
    assert "SYNTHETIC_FIXTURE" in syn_ing.validation_warnings[0]
    assert syn_q.n_observed_intervals == 48

    csv_path = tmp_path / "telemetry.csv"
    syn_df.to_csv(csv_path, index=False)

    adapter = CSVTelemetryAdapter(max_file_mb=10.0)
    aligned, ing, q = adapter.ingest_csv(
        csv_path=csv_path,
        facility_id="SYNTHETIC_DC_DEV",
        declared_power_unit="kW",
        source_timezone="UTC",
        target_frequency="1h",
    )
    assert len(aligned) == 48
    assert ing.is_synthetic is False
    assert ing.file_checksum_sha256 is not None
    assert q.completeness_pct == 100.0


def test_dst_fallback_out_of_order_and_irreducibly_ambiguous() -> None:
    # Europe/Berlin fall-back on 2025-10-26: 01:00, 02:00 (CEST), 02:00 (CET), 03:00
    # Provide them out-of-order (03:00 arrives before 01:00; the two 02:00s keep arrival order)
    df = pd.DataFrame(
        {
            "timestamp": [
                "2025-10-26 03:00:00",
                "2025-10-26 02:00:00",  # first 02:00 -> CEST (UTC 00:00)
                "2025-10-26 02:00:00",  # second 02:00 -> CET (UTC 01:00)
                "2025-10-26 01:00:00",
            ],
            "facility_power_kw": [1300.0, 1100.0, 1200.0, 1000.0],
        }
    )
    aligned, q = align_telemetry_timestamps(
        df,
        facility_id="DC_BER",
        source_timezone="Europe/Berlin",
        target_frequency="1h",
    )
    assert q.out_of_order_input is True
    assert q.n_observed_intervals == 4
    assert q.duplicate_timestamps_resolved == 0
    # Verify values stayed attached to their UTC timestamps: 23:00Z=1000, 00:00Z=1100, 01:00Z=1200, 02:00Z=1300
    assert aligned["facility_power_kw"].tolist() == [1000.0, 1100.0, 1200.0, 1300.0]

    # Single isolated naive 02:00 during fall-back is irreducibly ambiguous -> must fail clearly
    ambig_df = pd.DataFrame(
        {
            "timestamp": ["2025-10-26 02:00:00"],
            "facility_power_kw": [1100.0],
        }
    )
    with pytest.raises(ValueError, match="Ambiguous or invalid DST"):
        align_telemetry_timestamps(
            ambig_df,
            facility_id="DC_BER",
            source_timezone="Europe/Berlin",
            target_frequency="1h",
        )

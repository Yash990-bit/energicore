"""Tests for Phase 8.1 production data ingestion, freshness SLA, and negative paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from energicore.operations.ingestion import (
    IngestionStatus,
    ingest_demand_csv,
    ingest_demand_dataframe,
    read_ingestion_ledger,
)


def test_ingestion_success_and_ledger_persistence(tmp_path: Path) -> None:
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=24, freq="1h")
    df = pd.DataFrame({"timestamp": ts.astype(str), "demand": np.full(24, 50000.0)})
    ledger = tmp_path / "ingestion_ledger.json"

    canonical, report = ingest_demand_dataframe(
        raw_df=df,
        dataset_id="opsd_de_load",
        series_id="DE",
        source="unit_test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="MW",
        expected_unit="MW",
        max_staleness_hours=2.0,
        reference_now=pd.Timestamp("2025-01-02T00:00:00"),
        ledger_path=ledger,
    )

    assert canonical is not None
    assert report.status == IngestionStatus.INGESTION_SUCCESS.value
    assert report.n_rows == 24
    assert report.data_freshness_hours == 1.0
    assert len(read_ingestion_ledger(ledger)) == 1


def test_ingestion_detects_stale_partial_and_dst_duplicates(tmp_path: Path) -> None:
    # Stale data (10 hours behind reference_now)
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=10, freq="1h")
    stale_df = pd.DataFrame({"timestamp": ts.astype(str), "demand": np.full(10, 45000.0)})
    _, stale_report = ingest_demand_dataframe(
        raw_df=stale_df,
        dataset_id="eia930_erco_load",
        series_id="ERCO",
        source="unit_test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="MW",
        expected_unit="MW",
        max_staleness_hours=2.0,
        reference_now=pd.Timestamp("2025-01-01T20:00:00"),
    )
    assert stale_report.status == IngestionStatus.INGESTION_STALE.value
    assert stale_report.data_freshness_hours == 11.0

    # Partial data: missing hour, duplicate timestamp, negative & non-finite values (never interpolated)
    partial_df = pd.DataFrame(
        {
            "timestamp": [
                "2025-03-30T00:00:00+0100",
                "2025-03-30T00:00:00+0100",  # duplicate
                "2025-03-30T01:00:00+0100",
                # 02:00 CET -> 03:00 CEST (UTC 01:00 -> 02:00) missing gap:
                "2025-03-30T04:00:00+0200",
            ],
            "demand": [40000.0, 99999.0, -50.0, np.inf],
        }
    )
    canon, partial_report = ingest_demand_dataframe(
        raw_df=partial_df,
        dataset_id="opsd_de_load",
        series_id="DE",
        source="unit_test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="MW",
        expected_unit="MW",
        max_staleness_hours=2.0,
        reference_now=pd.Timestamp("2025-03-30T03:00:00"),
    )
    assert canon is not None
    assert partial_report.status == IngestionStatus.INGESTION_PARTIAL.value
    assert partial_report.duplicate_count == 1
    assert partial_report.missing_timestamp_count == 1
    assert partial_report.missing_count == 3  # gap + negative + inf


def test_ingestion_rejects_unit_mismatch_empty_and_malformed_csv(tmp_path: Path) -> None:
    df = pd.DataFrame({"timestamp": ["2025-01-01T00:00:00Z"], "demand": [100.0]})
    canon, unit_report = ingest_demand_dataframe(
        raw_df=df,
        dataset_id="x",
        series_id="X",
        source="test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="kWh",
        expected_unit="MW",
    )
    assert canon is None
    assert unit_report.status == IngestionStatus.INGESTION_REJECTED.value

    _, empty_report = ingest_demand_dataframe(
        raw_df=pd.DataFrame(),
        dataset_id="x",
        series_id="X",
        source="test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="MW",
        expected_unit="MW",
    )
    assert empty_report.status == IngestionStatus.INGESTION_REJECTED.value

    missing_csv = tmp_path / "does_not_exist.csv"
    _, missing_report = ingest_demand_csv(
        csv_path=missing_csv,
        dataset_id="x",
        series_id="X",
        source="test",
        timestamp_col="timestamp",
        value_col="demand",
        unit="MW",
    )
    assert missing_report.status == IngestionStatus.INGESTION_FAILED.value

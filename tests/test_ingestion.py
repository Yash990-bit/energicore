"""Tests for data ingestion and schema inspection."""

from __future__ import annotations

from pathlib import Path

import pytest

from energicore.data.ingestion import inspect_schema, load_raw_dataset


def test_load_and_inspect_semicolon_decimal_comma(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.txt"
    csv_path.write_text(
        '"";"MT_001";"MT_002"\n'
        '"2011-01-01 00:15:00";1,5;0\n'
        '"2011-01-01 00:30:00";2,25;3,5\n'
        '"2011-01-01 00:45:00";3,0;4,0\n',
        encoding="utf-8",
    )
    df = load_raw_dataset(csv_path, delimiter=";", decimal=",", timestamp_column="timestamp")
    assert list(df.columns) == ["timestamp", "MT_001", "MT_002"]
    assert len(df) == 3
    assert df["MT_001"].iloc[1] == pytest.approx(2.25)

    schema = inspect_schema(df, csv_path)
    assert schema.row_count == 3
    assert schema.consumer_count == 2
    assert schema.inferred_frequency == "15min"
    assert schema.duplicate_timestamp_count == 0
    assert schema.total_missing_values == 0


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "nonexistent.txt")


def test_load_malformed_timestamps_coerced_to_nat(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_ts.txt"
    csv_path.write_text(
        '"";"MT_001"\n'
        '"not-a-date";1,0\n'
        '"2011-01-01 00:15:00";2,0\n',
        encoding="utf-8",
    )
    df = load_raw_dataset(csv_path)
    assert df["timestamp"].isna().sum() == 1
    assert df["MT_001"].iloc[1] == pytest.approx(2.0)

"""Data ingestion and schema inspection for the UCI ElectricityLoadDiagrams20112014 dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.utils.logging_config import get_logger

logger = get_logger("data.ingestion")


@dataclass(frozen=True)
class SchemaSummary:
    """Structured schema inspection summary of the raw ingested dataset."""

    file_path: str
    row_count: int
    column_count: int
    consumer_count: int
    timestamp_column: str
    sample_consumer_ids: list[str]
    datetime_min: str | None
    datetime_max: str | None
    inferred_frequency: str | None
    dtypes: dict[str, int]
    total_missing_values: int
    duplicate_timestamp_count: int
    duplicate_column_count: int
    documented_unit: str
    delimiter: str
    decimal: str
    memory_usage_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_raw_dataset(
    file_path: Path,
    delimiter: str = ";",
    decimal: str = ",",
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Load the extracted electricity consumption text file into a Pandas DataFrame.

    The raw UCI file has an unnamed first column (empty header `""`) containing
    timestamps, followed by consumer ID columns (`MT_001` .. `MT_370`).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Extracted dataset file not found: {file_path}")

    logger.info(
        "Loading raw dataset from %s (delimiter=%r, decimal=%r)",
        file_path,
        delimiter,
        decimal,
    )

    df = pd.read_csv(
        file_path,
        sep=delimiter,
        decimal=decimal,
        low_memory=False,
    )

    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {file_path}")

    # Rename the unnamed first column to the configured timestamp column name
    first_col = df.columns[0]
    if str(first_col).startswith("Unnamed:") or str(first_col).strip() == "":
        df = df.rename(columns={first_col: timestamp_column})
    elif first_col != timestamp_column:
        logger.warning(
            "First column is named %r instead of %r; renaming to %r.",
            first_col,
            timestamp_column,
            timestamp_column,
        )
        df = df.rename(columns={first_col: timestamp_column})

    # Parse timestamp column without silently dropping unparseable values
    parsed_ts = pd.to_datetime(df[timestamp_column], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    failed_ts_count = int(parsed_ts.isna().sum())
    if failed_ts_count > 0:
        logger.warning(
            "Detected %d rows with unparseable timestamps in column %r.",
            failed_ts_count,
            timestamp_column,
        )
    df[timestamp_column] = parsed_ts

    # Ensure consumer columns are numeric (float64)
    consumer_cols = [c for c in df.columns if c != timestamp_column]
    for col in consumer_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info(
        "Loaded DataFrame with %d rows and %d columns (%d consumer series).",
        len(df),
        df.shape[1],
        len(consumer_cols),
    )
    return df


def inspect_schema(
    df: pd.DataFrame,
    file_path: Path,
    timestamp_column: str = "timestamp",
    documented_unit: str = "kW",
    delimiter: str = ";",
    decimal: str = ",",
) -> SchemaSummary:
    """Inspect the ingested DataFrame and return a SchemaSummary."""
    if timestamp_column not in df.columns:
        raise KeyError(f"Timestamp column {timestamp_column!r} not found in DataFrame.")

    consumer_cols = [c for c in df.columns if c != timestamp_column]
    ts_series = df[timestamp_column]
    valid_ts = ts_series.dropna()

    dt_min = valid_ts.min().isoformat() if not valid_ts.empty else None
    dt_max = valid_ts.max().isoformat() if not valid_ts.empty else None

    inferred_freq: str | None = None
    if len(valid_ts) >= 3:
        sorted_unique_ts = pd.DatetimeIndex(valid_ts.drop_duplicates().sort_values())
        inferred_freq = pd.infer_freq(sorted_unique_ts[: min(1000, len(sorted_unique_ts))])
        if inferred_freq is None:
            diffs = sorted_unique_ts.to_series().diff().dropna()
            if not diffs.empty:
                inferred_freq = str(diffs.mode().iloc[0])

    dtype_counts: dict[str, int] = {}
    for dtype_str, count in df.dtypes.astype(str).value_counts().items():
        dtype_counts[str(dtype_str)] = int(count)

    duplicate_ts_count = int(ts_series.duplicated().sum())
    duplicate_col_count = int(df.columns.duplicated().sum())
    total_missing = int(df.isna().sum().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    summary = SchemaSummary(
        file_path=str(file_path),
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        consumer_count=int(len(consumer_cols)),
        timestamp_column=timestamp_column,
        sample_consumer_ids=[str(c) for c in consumer_cols[:10]],
        datetime_min=dt_min,
        datetime_max=dt_max,
        inferred_frequency=inferred_freq,
        dtypes=dtype_counts,
        total_missing_values=total_missing,
        duplicate_timestamp_count=duplicate_ts_count,
        duplicate_column_count=duplicate_col_count,
        documented_unit=documented_unit,
        delimiter=delimiter,
        decimal=decimal,
        memory_usage_mb=round(memory_mb, 2),
    )
    logger.info(
        "Schema summary: %d rows x %d cols (%d consumers), range=[%s, %s], freq=%s, dup_ts=%d, missing=%d",
        summary.row_count,
        summary.column_count,
        summary.consumer_count,
        summary.datetime_min,
        summary.datetime_max,
        summary.inferred_frequency,
        summary.duplicate_timestamp_count,
        summary.total_missing_values,
    )
    return summary

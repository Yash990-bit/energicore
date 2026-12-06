"""Machine-readable and Markdown data quality reporting for EnergiCore."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from energicore.data.aggregation import AggregationResult
from energicore.data.cleaning import CleaningResult
from energicore.data.download import DownloadResult
from energicore.data.ingestion import SchemaSummary
from energicore.data.splitting import SplitMetadata
from energicore.data.validation import ValidationReport
from energicore.utils.logging_config import get_logger

logger = get_logger("quality.reports")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def generate_all_reports(
    data_quality_dir: Path,
    dataset_summary_dir: Path,
    dataset_source: str,
    dataset_license: str,
    download_result: DownloadResult,
    schema_summary: SchemaSummary,
    validation_report: ValidationReport,
    cleaning_result: CleaningResult,
    aggregation_result: AggregationResult,
    split_metadata: SplitMetadata,
) -> dict[str, Path]:
    """Generate all required JSON, CSV, and Markdown quality/summary reports."""
    data_quality_dir.mkdir(parents=True, exist_ok=True)
    dataset_summary_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    # 1. consumer_statistics.csv
    consumer_stats_path = dataset_summary_dir / "consumer_statistics.csv"
    validation_report.consumer_stats.to_csv(consumer_stats_path, index=False)

    # 2. cleaning_summary.json
    cleaning_summary_path = dataset_summary_dir / "cleaning_summary.json"
    _write_json(cleaning_summary_path, cleaning_result.summary)

    # 3. dataset_summary.json
    dataset_summary = {
        "generated_at": generated_at,
        "dataset_source": dataset_source,
        "download_url": download_result.url,
        "license": dataset_license,
        "retrieval_timestamp": download_result.retrieval_timestamp,
        "archive_filename": download_result.file_path.name,
        "archive_size_bytes": download_result.size_bytes,
        "sha256_checksum": download_result.sha256,
        "raw_schema": schema_summary.to_dict(),
        "processed_aggregation": aggregation_result.metadata,
        "splits": split_metadata.to_dict(),
    }
    dataset_summary_path = dataset_summary_dir / "dataset_summary.json"
    _write_json(dataset_summary_path, dataset_summary)

    # 4. data_quality_report.json
    dq_report = {
        "generated_at": generated_at,
        "dataset_source": dataset_source,
        "download_url": download_result.url,
        "license": dataset_license,
        "retrieval_timestamp": download_result.retrieval_timestamp,
        "archive_filename": download_result.file_path.name,
        "sha256_checksum": download_result.sha256,
        "overall_validation_status": validation_report.overall_status.value,
        "validation_status_counts": validation_report.status_counts,
        "dataset_metrics": validation_report.dataset_metrics,
        "checks": [c.to_dict() for c in validation_report.checks],
        "cleaning_summary": cleaning_result.summary,
        "hourly_aggregation": aggregation_result.metadata,
        "splits": split_metadata.to_dict(),
    }
    dq_json_path = data_quality_dir / "data_quality_report.json"
    _write_json(dq_json_path, dq_report)

    # 5. data_quality_report.md
    dq_md_path = data_quality_dir / "data_quality_report.md"
    md_lines = [
        "# EnergiCore Phase 1 — Data Quality Report",
        "",
        f"**Generated:** `{generated_at}`  ",
        f"**Dataset Source:** {dataset_source}  ",
        f"**Download URL:** `{download_result.url}`  ",
        f"**License:** {dataset_license}  ",
        f"**Archive:** `{download_result.file_path.name}` ({download_result.size_bytes:,} bytes)  ",
        f"**SHA-256:** `{download_result.sha256}`  ",
        f"**Overall Validation Status:** **{validation_report.overall_status.value}**",
        "",
        "## 1. Raw Dataset Dimensions & Coverage",
        "",
        f"- **Rows (15-min intervals):** {schema_summary.row_count:,}",
        f"- **Columns:** {schema_summary.column_count:,} ({schema_summary.consumer_count} consumers + 1 timestamp)",
        f"- **Date Range:** `{schema_summary.datetime_min}` to `{schema_summary.datetime_max}`",
        f"- **Inferred Frequency:** `{schema_summary.inferred_frequency}`",
        f"- **Documented Unit:** `{schema_summary.documented_unit}`",
        f"- **Date Coverage:** {validation_report.dataset_metrics['date_coverage_pct']}%",
        f"- **Overall Explicit Missing (NaN) %:** {validation_report.dataset_metrics['overall_missing_pct']}%",
        f"- **Duplicate Timestamps:** {validation_report.dataset_metrics['duplicate_timestamp_count']}",
        "",
        "## 2. Validation Check Results",
        "",
        "| Check | Category | Status | Details |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for chk in validation_report.checks:
        md_lines.append(
            f"| `{chk.name}` | {chk.category} | **{chk.status.value}** | {chk.message} |"
        )

    cs = cleaning_result.summary
    agg = aggregation_result.metadata
    sp = split_metadata.to_dict()
    md_lines.extend(
        [
            "",
            "## 3. Cleaning & Anomaly Flagging Summary",
            "",
            f"- **Missing Data Policy:** `{cs['missing_data_policy']}`",
            f"- **Duplicate Columns Removed:** {cs['removed_duplicate_columns']}",
            f"- **Duplicate Timestamp Rows Removed:** {cs['removed_duplicate_timestamp_rows']}",
            f"- **Infinities Replaced with NaN:** {cs['infinities_replaced_with_nan']}",
            f"- **Leading-Zero Onboarding Cells Flagged:** {cs['leading_zero_cells_flagged']:,} (across {cs['consumers_with_leading_zeros']} consumers)",
            f"- **Combined Outlier Cells Flagged (IQR + Rolling MAD):** {cs['combined_outlier_cells']:,} (across {cs['consumers_with_outliers']} consumers)",
            "",
            "## 4. Hourly Aggregation Summary",
            "",
            f"- **Method:** `{agg['method']}` (15-min kW -> hourly mean kW = hourly kWh; interval convention: `{agg['interval_convention']}`)",
            f"- **Total Hours:** {agg['total_hours']:,}",
            f"- **Total Tidy Rows:** {agg['total_tidy_rows']:,}",
            f"- **Complete 4-Interval Windows:** {agg['complete_windows']:,}",
            f"- **Incomplete Windows:** {agg['incomplete_windows']:,}",
            f"- **Missing Windows:** {agg['missing_windows']:,}",
            f"- **Quality Flag Distribution:** `{agg['quality_flag_counts']}`",
            "",
            "## 5. Chronological Train / Validation / Test Splits",
            "",
            f"- **Temporal Leakage Verified:** `{sp['temporal_leakage_verified']}`",
            f"- **Train ({sp['train']['actual_ratio']*100:.2f}%):** `{sp['train']['start']}` to `{sp['train']['end']}` ({sp['train']['unique_timestamps']:,} hours, {sp['train']['rows']:,} rows)",
            f"- **Validation ({sp['validation']['actual_ratio']*100:.2f}%):** `{sp['validation']['start']}` to `{sp['validation']['end']}` ({sp['validation']['unique_timestamps']:,} hours, {sp['validation']['rows']:,} rows)",
            f"- **Test ({sp['test']['actual_ratio']*100:.2f}%):** `{sp['test']['start']}` to `{sp['test']['end']}` ({sp['test']['unique_timestamps']:,} hours, {sp['test']['rows']:,} rows)",
            "",
        ]
    )

    dq_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    logger.info("Generated all quality and summary reports in %s and %s.", data_quality_dir, dataset_summary_dir)
    return {
        "data_quality_report_json": dq_json_path,
        "data_quality_report_md": dq_md_path,
        "dataset_summary_json": dataset_summary_path,
        "consumer_statistics_csv": consumer_stats_path,
        "cleaning_summary_json": cleaning_summary_path,
    }

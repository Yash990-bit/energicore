"""End-to-end Phase 1 data engineering pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from energicore.config.settings import PipelineConfig, load_config
from energicore.data.aggregation import aggregate_to_hourly, save_hourly_outputs
from energicore.data.cleaning import clean_dataset
from energicore.data.download import DownloadResult, compute_sha256, download_dataset, validate_archive
from energicore.data.extraction import extract_dataset
from energicore.data.ingestion import inspect_schema, load_raw_dataset
from energicore.data.splitting import compute_chronological_splits, save_split_metadata
from energicore.quality.reports import generate_all_reports
from energicore.utils.logging_config import get_logger, log_stage, setup_logging


@dataclass
class PipelineOutputs:
    """Paths and key summaries produced by a completed pipeline run."""

    output_paths: dict[str, Path]
    validation_status: str
    total_tidy_rows: int
    total_hours: int


def run_phase1_pipeline(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    force_download: bool = False,
    skip_download: bool = False,
    force_rerun: bool = False,
) -> PipelineOutputs:
    """Execute the full Phase 1 data engineering pipeline end-to-end."""
    cfg: PipelineConfig = load_config(config_path=config_path, project_root=project_root)
    setup_logging(level=cfg.logging.level, log_format=cfg.logging.format)
    logger = get_logger("pipeline")

    # Stage 1: Download
    with log_stage("1. Dataset Download", logger):
        archive_path = cfg.paths.raw_dir / cfg.dataset.archive_filename
        if skip_download:
            validate_archive(archive_path, min_expected_bytes=cfg.download.min_expected_bytes)
            dl_result = DownloadResult(
                url=cfg.dataset.download_url,
                file_path=archive_path,
                size_bytes=archive_path.stat().st_size,
                sha256=compute_sha256(archive_path, chunk_size=cfg.download.chunk_size_bytes),
                skipped=True,
                retrieval_timestamp="skipped_existing_local",
            )
            logger.info("Skipped download as requested; verified existing archive %s", archive_path)
        else:
            dl_result = download_dataset(
                url=cfg.dataset.download_url,
                dest_dir=cfg.paths.raw_dir,
                filename=cfg.dataset.archive_filename,
                timeout_seconds=cfg.download.timeout_seconds,
                chunk_size_bytes=cfg.download.chunk_size_bytes,
                min_expected_bytes=cfg.download.min_expected_bytes,
                force=force_download,
            )

    # Stage 2: Extraction
    with log_stage("2. Archive Extraction", logger):
        ex_result = extract_dataset(
            archive_path=dl_result.file_path,
            dest_dir=cfg.paths.interim_dir,
            expected_filename=cfg.dataset.extracted_filename,
            force=force_rerun,
        )

    # Stage 3: Ingestion & Schema Inspection
    with log_stage("3. Ingestion & Schema Inspection", logger):
        raw_df = load_raw_dataset(
            file_path=ex_result.extracted_path,
            delimiter=cfg.dataset.delimiter,
            decimal=cfg.dataset.decimal,
            timestamp_column=cfg.dataset.timestamp_column,
        )
        schema_summary = inspect_schema(
            df=raw_df,
            file_path=ex_result.extracted_path,
            timestamp_column=cfg.dataset.timestamp_column,
            documented_unit=cfg.dataset.documented_unit,
            delimiter=cfg.dataset.delimiter,
            decimal=cfg.dataset.decimal,
        )

    # Stage 4: Data Quality Validation
    with log_stage("4. Data Quality Validation", logger):
        validation_report = None
        from energicore.data.validation import validate_dataset

        validation_report = validate_dataset(
            df=raw_df,
            timestamp_column=cfg.dataset.timestamp_column,
            expected_consumers=cfg.dataset.expected_consumers,
            expected_frequency=cfg.dataset.expected_frequency,
        )
        if validation_report.overall_status.value == "FAIL":
            failed_checks = [c.name for c in validation_report.checks if c.status.value == "FAIL"]
            raise RuntimeError(f"Critical validation checks failed: {failed_checks}")

    # Stage 5: Transparent Cleaning & Anomaly Flagging
    with log_stage("5. Data Cleaning & Anomaly Flagging", logger):
        cleaning_result = clean_dataset(
            df=raw_df,
            timestamp_column=cfg.dataset.timestamp_column,
            missing_data_policy=cfg.cleaning.missing_data_policy,
            handle_infinities=cfg.cleaning.handle_infinities,
            flag_leading_zeros=cfg.cleaning.flag_leading_zeros,
            outlier_enabled=cfg.cleaning.outlier_detection.enabled,
            iqr_multiplier=cfg.cleaning.outlier_detection.iqr_multiplier,
            rolling_window_steps=cfg.cleaning.outlier_detection.rolling_window_steps,
            rolling_z_threshold=cfg.cleaning.outlier_detection.rolling_z_threshold,
        )

    # Stage 6: Hourly Aggregation
    with log_stage("6. Hourly Aggregation", logger):
        agg_result = aggregate_to_hourly(
            cleaned_df=cleaning_result.cleaned_df,
            leading_zero_mask=cleaning_result.leading_zero_mask,
            outlier_mask=cleaning_result.outlier_mask,
            timestamp_column=cfg.dataset.timestamp_column,
            expected_obs_per_hour=cfg.aggregation.expected_obs_per_hour,
            min_obs_for_complete=cfg.aggregation.min_obs_for_complete,
            method=cfg.aggregation.method,
        )
        agg_paths = save_hourly_outputs(
            result=agg_result,
            processed_dir=cfg.paths.processed_dir,
            summary_dir=cfg.paths.dataset_summary_dir,
        )

    # Stage 7: Chronological Train/Val/Test Splitting
    with log_stage("7. Chronological Splitting", logger):
        _, split_meta = compute_chronological_splits(
            df=agg_result.hourly_tidy_df,
            timestamp_column="timestamp",
            train_ratio=cfg.splitting.train_ratio,
            val_ratio=cfg.splitting.val_ratio,
            test_ratio=cfg.splitting.test_ratio,
        )
        split_meta_path = save_split_metadata(split_meta, cfg.paths.processed_dir)

    # Stage 8: Data Quality & Summary Reporting
    with log_stage("8. Quality & Summary Reporting", logger):
        report_paths = generate_all_reports(
            data_quality_dir=cfg.paths.data_quality_dir,
            dataset_summary_dir=cfg.paths.dataset_summary_dir,
            dataset_source=cfg.dataset.source_page,
            dataset_license=cfg.dataset.license,
            download_result=dl_result,
            schema_summary=schema_summary,
            validation_report=validation_report,
            cleaning_result=cleaning_result,
            aggregation_result=agg_result,
            split_metadata=split_meta,
        )

    all_paths = {**agg_paths, "split_metadata_json": split_meta_path, **report_paths}
    for name, path in all_paths.items():
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Required pipeline output missing or empty: {name} -> {path}")

    logger.info("Phase 1 pipeline completed successfully. Verified %d output files.", len(all_paths))
    return PipelineOutputs(
        output_paths=all_paths,
        validation_status=validation_report.overall_status.value,
        total_tidy_rows=agg_result.metadata["total_tidy_rows"],
        total_hours=agg_result.metadata["total_hours"],
    )

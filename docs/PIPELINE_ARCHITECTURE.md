# Pipeline Architecture

The Phase 1 pipeline is modularized under `src/energicore/` and orchestrated by `src/energicore/data/pipeline.py` (`scripts/run_pipeline.py`):

```text
UCI Archive (.zip)
   │
   ▼  [1. download.py] Streaming download + Content-Length + SHA-256 + ZIP validation
data/raw/LD2011_2014.txt.zip (preserved, never modified)
   │
   ▼  [2. extraction.py] Non-destructive extraction
data/interim/LD2011_2014.txt
   │
   ▼  [3. ingestion.py] Semicolon/decimal-comma parsing + SchemaSummary
   │
   ▼  [4. validation.py + quality/checks.py] Structural, temporal, value & consumer checks
   │
   ▼  [5. cleaning.py] Chronological sort, dedup, inf->NaN, leading-zero & IQR+MAD outlier flags
   │
   ▼  [6. aggregation.py] Interval-ending 15min -> 1h mean (kWh), tidy + total Parquet
data/processed/hourly_consumption.parquet
data/processed/hourly_aggregate_total.parquet
   │
   ▼  [7. splitting.py] Chronological 70/15/15 split + leakage assertions
data/processed/split_metadata.json
   │
   ▼  [8. quality/reports.py] JSON, CSV, and Markdown audit reports
reports/data_quality/* & reports/dataset_summary/*
```

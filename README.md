# EnergiCore

**EnergiCore** is an energy intelligence platform built to forecast electricity demand, predict peak loads, detect consumption anomalies, and support electricity planning for grid operators and data center infrastructure teams.

---

## 1. The Problem & Why Electricity Demand Forecasting Matters

Electricity cannot be stored cheaply at grid scale; supply and demand must be balanced continuously in real time. Accurate short- and medium-term demand forecasting enables:
- **Peak load management** and capacity planning for data centers and utilities.
- **Reduced reserve margin waste** and lower carbon intensity by avoiding last-minute peaker plants.
- **Early anomaly detection** for meter faults, unexpected load spikes, and infrastructure drift.

## 2. Phase 1 Scope: Data Engineering Foundation

Phase 1 delivers a **complete, reproducible, tested electricity consumption data engineering pipeline** — with **no forecasting models yet** — producing clean, validated, leakage-free analytical datasets for Phase 2:
1. Streaming download of the official UCI dataset with SHA-256 verification.
2. Non-destructive archive extraction preserving raw files.
3. Schema inspection and DST/continuity verification.
4. Structural, temporal, value, and consumer-level quality validation (`PASS` / `WARNING` / `FAIL`).
5. Transparent cleaning (preserving raw readings and flagging leading-zero onboarding periods and statistical outliers).
6. Hourly aggregation into tidy (`hourly_consumption.parquet`) and system-total (`hourly_aggregate_total.parquet`) Parquet datasets.
7. Chronological 70% / 15% / 15% train/validation/test splitting with zero temporal leakage.
8. Machine-readable (JSON/CSV) and Markdown data quality reports.

## 3. Dataset Source & License

- **Dataset:** UCI `ElectricityLoadDiagrams20112014` (`LD2011_2014.txt.zip`)
- **Official Page:** https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
- **Download URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip`
- **License:** CC BY 4.0 (Artur Trindade)
- **Verified Archive SHA-256:** `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1`
- **Dimensions:** `140,256` 15-minute intervals × `370` consumers (`MT_001`–`MT_370`), `2011-01-01 00:15:00` to `2015-01-01 00:00:00`
- **Original Units:** `kW` at 15-minute intervals (semicolon-separated `;`, decimal comma `,`).

## 4. Repository Architecture

```text
energicore/
├── configs/data_config.yaml         # Pipeline configuration
├── data/
│   ├── raw/                         # Preserved compressed archive (gitignored)
│   ├── interim/                     # Extracted raw text file (gitignored)
│   └── processed/                   # Parquet datasets (gitignored) & split_metadata.json
├── docs/                            # Technical documentation
├── notebooks/
│   ├── 01_dataset_exploration.ipynb # Exploratory data analysis
│   └── 02_data_quality_analysis.ipynb
├── reports/
│   ├── data_quality/                # JSON & Markdown quality reports
│   ├── dataset_summary/             # Consumer stats, cleaning & aggregation summaries
│   └── figures/                     # Reproducible EDA & quality charts
├── scripts/run_pipeline.py          # CLI pipeline entrypoint
├── src/energicore/
│   ├── config/settings.py           # YAML config loader & validator
│   ├── data/                        # download, extraction, ingestion, validation, cleaning, aggregation, splitting, pipeline
│   ├── quality/                     # checks & reports
│   └── utils/logging_config.py      # Centralized stage logging
└── tests/                           # Pytest unit & end-to-end integration tests
```

## 5. Installation (macOS Apple Silicon / Python 3.11+)

```bash
git clone https://github.com/Yash990-bit/energicore.git
cd energicore

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

*(Alternatively, using `uv`: `uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"`.)*

## 6. Configuration

All pipeline parameters live in [configs/data_config.yaml](file:///Users/yashraghubanshi/Desktop/energicore/configs/data_config.yaml):
- Dataset URL, expected consumer count (`370`), expected frequency (`15min`), delimiter (`;`), decimal (`,`).
- Cleaning policy (`preserve_with_flags`), leading-zero flagging, and outlier detection thresholds (`iqr_multiplier: 3.0`, `rolling_window_steps: 96`, `rolling_z_threshold: 5.0`).
- Aggregation settings (`1h`, `method: mean`, `output_unit: kWh`).
- Chronological split ratios (`0.70 / 0.15 / 0.15`).

## 7. Running the Pipeline

```bash
# Full run (downloads if not present or invalid, then processes everything)
python scripts/run_pipeline.py

# Skip download when valid raw archive already exists
python scripts/run_pipeline.py --skip-download

# Force re-extraction and recomputation
python scripts/run_pipeline.py --force-rerun
```

## 8. Running Tests

```bash
pytest --cov=energicore --cov-report=term-missing
```

Verified result: **20/20 tests passing**, **91% coverage** across `src/energicore`.

## 9. Generated Outputs

- `data/processed/hourly_consumption.parquet` — `12,973,680` tidy rows (`35,064` hours × `370` consumers, `82.67 MB`).
- `data/processed/hourly_aggregate_total.parquet` — `35,064` system-total hourly rows (`0.65 MB`) for Phase 2 forecasting.
- `data/processed/split_metadata.json` — Chronological train/validation/test boundaries.
- `reports/data_quality/data_quality_report.{json,md}` — Full validation & pipeline audit.
- `reports/dataset_summary/{dataset_summary.json,cleaning_summary.json,consumer_statistics.csv,hourly_aggregation_summary.csv}`.

## 10. Methodology Summary

- **Data Quality:** Checks structural, temporal (including Portugal DST transition dates), value, and consumer-level metrics using explicit `PASS` / `WARNING` / `FAIL` / `NOT_EVALUATED` statuses.
- **Missing-Data & Leading Zeros:** Raw `NaN` count is `0`. `212 / 370` consumers have leading zeros before grid onboarding (`9,958,262` 15-min cells); these are preserved and flagged as `NOT_YET_ACTIVE` rather than imputed or dropped.
- **Outliers:** Flagged (not deleted) using combined per-consumer IQR (`3.0 * IQR`) and past-only 24-hour rolling MAD (`z > 5.0`).
- **Hourly Aggregation:** Per UCI documentation, 15-min values are `kW` (divide by 4 for 15-min `kWh`). Using interval-ending grouping (`00:15..01:00` → `00:00`), the hourly `mean(kW)` equals hourly `kWh` (`sum(kW / 4)`).
- **Splitting:** Chronological by unique timestamp (`70% / 15% / 15%`) with strict non-overlapping boundaries (`train_end < val_start` and `val_end < test_start`).

## 11. Current Limitations

- No exogenous weather or calendar-holiday features are joined yet (planned for Phase 2).
- `NOT_YET_ACTIVE` leading-zero periods remain in the tidy Parquet table (consumers of Phase 2 should filter `quality_flag != 'NOT_YET_ACTIVE'` for per-consumer modeling).

## 12. Future Roadmap

- **Phase 2:** Feature engineering (calendar, lag/rolling, weather), baseline & ML forecasting models (LightGBM, Nixtla/StatsForecast, PyTorch/TimesFM evaluation).
- **Phase 3:** Peak load prediction, anomaly detection service, FastAPI serving, and OpenTelemetry observability.

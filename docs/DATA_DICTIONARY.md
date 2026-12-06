# Data Dictionary — Processed Parquet Datasets

## 1. `data/processed/hourly_consumption.parquet`

Tidy analytical table (`12,973,680` rows = `35,064` hours × `370` consumers).

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `timestamp` | `datetime64[ns]` | UTC/Naive | Start of the 1-hour window (`2011-01-01 00:00:00` to `2014-12-31 23:00:00`). |
| `consumer_id` | `string` | — | Original consumer identifier (`MT_001` through `MT_370`). |
| `consumption` | `float64` | `kWh` (hourly mean `kW`) | Hourly electricity consumption (`mean` of available 15-min `kW` readings; equal to `sum(kW/4)` in `kWh` for complete 4-interval hours). |
| `observation_count` | `int8` | count (`0`–`4`) | Number of valid non-NaN 15-minute readings in the hour. |
| `is_complete` | `bool` | — | `True` when `observation_count == 4`. |
| `quality_flag` | `string` | — | `VALID`, `NOT_YET_ACTIVE`, `INCOMPLETE_WINDOW`, `OUTLIER_FLAGGED`, or `MISSING`. |

## 2. `data/processed/hourly_aggregate_total.parquet`

System-wide hourly series (`35,064` rows) prepared for Phase 2 aggregate forecasting.

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `timestamp` | `datetime64[ns]` | — | Start of the 1-hour window. |
| `total_consumption` | `float64` | `kWh` | Sum of hourly consumption across all 370 consumers. |
| `active_consumer_count` | `int32` | count | Consumers with non-missing readings not in `NOT_YET_ACTIVE` state. |
| `complete_consumer_count` | `int32` | count | Consumers with `observation_count == 4` in that hour. |
| `outlier_consumer_count` | `int32` | count | Consumers flagged with `OUTLIER_FLAGGED` in that hour. |

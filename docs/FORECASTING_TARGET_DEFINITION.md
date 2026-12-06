# Forecasting Target Definition

## Primary Target
- **Target Name:** `total_consumption`
- **Source Table:** `data/processed/hourly_aggregate_total.parquet`
- **Unit:** `kWh` (hourly energy consumption, numerically equal to the sum of each consumer's hourly mean `kW` across complete 4-interval hours)
- **Frequency:** Hourly (`1h`), continuous grid from `2011-01-01 00:00:00` to `2014-12-31 23:00:00` (`35,064` timestamps)
- **Forecast Horizon:** `24` hours ahead (`h = 1, 2, ..., 24`) from each forecast origin `t` (predicting `t + 1h` through `t + 24h`)
- **Timestamp Convention:** Timezone-naive `datetime64[ns]` representing the start of the 1-hour window (from interval-ending 15-min aggregation in Phase 1).

## Aggregation & Eligibility Logic
- Each hourly `total_consumption` value is the sum across all `370` consumers of their hourly `consumption` (`mean` of four 15-minute `kW` readings).
- Every hour in the dataset has `complete_consumer_count == 370` (`4/4` 15-minute observations per consumer) and `0` missing (`NaN`) values.
- `NOT_YET_ACTIVE` consumers contribute `0.0` kWh prior to onboarding, which accurately reflects zero grid draw before connection while `active_consumer_count` tracks the number of connected consumers (`158` to `370`).
- `OUTLIER_FLAGGED` readings (`13,972` consumer-hours) are retained in `total_consumption` because legitimate industrial/commercial load peaks occur in grid demand.

## Limitations
- No exogenous weather (temperature, irradiance) or verified Portuguese holiday calendar is available in the UCI dataset.
- The UCI dataset represents 370 anonymized electricity consumers in Portugal, not data centers specifically.

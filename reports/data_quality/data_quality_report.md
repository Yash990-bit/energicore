# EnergiCore Phase 1 — Data Quality Report

**Generated:** `2026-12-06T13:38:38.120734+00:00`  
**Dataset Source:** https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014  
**Download URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip`  
**License:** CC BY 4.0  
**Archive:** `LD2011_2014.txt.zip` (261,335,609 bytes)  
**SHA-256:** `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1`  
**Overall Validation Status:** **WARNING**

## 1. Raw Dataset Dimensions & Coverage

- **Rows (15-min intervals):** 140,256
- **Columns:** 371 (370 consumers + 1 timestamp)
- **Date Range:** `2011-01-01T00:15:00` to `2015-01-01T00:00:00`
- **Inferred Frequency:** `15min`
- **Documented Unit:** `kW`
- **Date Coverage:** 100.0%
- **Overall Explicit Missing (NaN) %:** 0.0%
- **Duplicate Timestamps:** 0

## 2. Validation Check Results

| Check | Category | Status | Details |
| :--- | :--- | :--- | :--- |
| `timestamp_column_and_dtype` | structural | **PASS** | Timestamp column 'timestamp' present=True, datetime_dtype=True, unparseable_nulls=0. |
| `consumer_count_and_uniqueness` | structural | **PASS** | Found 370 consumer columns (expected 370), duplicate columns=0. |
| `timestamp_uniqueness_and_ordering` | structural | **PASS** | Duplicate timestamps=0, monotonic_increasing=True. |
| `temporal_continuity_and_spacing` | temporal | **PASS** | Expected grid=140256, observed unique=140256, missing timestamps=0, unexpected intervals=0. |
| `numeric_dtypes` | value | **PASS** | Non-numeric consumer columns: 0. |
| `missing_and_infinite_values` | value | **PASS** | Missing (NaN) cells=0 (0.0000%), infinite cells=0. |
| `negative_readings` | value | **PASS** | Negative electricity readings=0. |
| `zeros_and_leading_onboarding` | value | **WARNING** | Total zeros=10,457,342 (leading onboarding zeros=9,958,262 across 212 consumers; active-period zeros=499,080); constant-value series=0. |

## 3. Cleaning & Anomaly Flagging Summary

- **Missing Data Policy:** `preserve_with_flags`
- **Duplicate Columns Removed:** 0
- **Duplicate Timestamp Rows Removed:** 0
- **Infinities Replaced with NaN:** 0
- **Leading-Zero Onboarding Cells Flagged:** 9,958,262 (across 212 consumers)
- **Combined Outlier Cells Flagged (IQR + Rolling MAD):** 37,334 (across 88 consumers)

## 4. Hourly Aggregation Summary

- **Method:** `mean` (15-min kW -> hourly mean kW = hourly kWh; interval convention: `ending`)
- **Total Hours:** 35,064
- **Total Tidy Rows:** 12,973,680
- **Complete 4-Interval Windows:** 12,973,680
- **Incomplete Windows:** 0
- **Missing Windows:** 0
- **Quality Flag Distribution:** `{'VALID': 10470147, 'NOT_YET_ACTIVE': 2489561, 'OUTLIER_FLAGGED': 13972}`

## 5. Chronological Train / Validation / Test Splits

- **Temporal Leakage Verified:** `True`
- **Train (70.00%):** `2011-01-01T00:00:00` to `2013-10-19T15:00:00` (24,544 hours, 9,081,280 rows)
- **Validation (15.00%):** `2013-10-19T16:00:00` to `2014-05-26T19:00:00` (5,260 hours, 1,946,200 rows)
- **Test (15.00%):** `2014-05-26T20:00:00` to `2014-12-31T23:00:00` (5,260 hours, 1,946,200 rows)

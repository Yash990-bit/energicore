# Backtesting Methodology

## 1. Chronological Split Isolation
Phase 2 preserves the exact chronological boundaries from `data/processed/split_metadata.json`:
- **Train:** `2011-01-01T00:00:00` → `2013-10-19T15:00:00` (`24,544` hours)
- **Validation:** `2013-10-19T16:00:00` → `2014-05-26T19:00:00` (`5,260` hours)
- **Test:** `2014-05-26T20:00:00` → `2014-12-31T23:00:00` (`5,260` hours)

## 2. Rolling-Origin Evaluation (`evaluation/backtesting.py`)
- **Horizon:** `24` hours (`h = 1..24`).
- **Origin Stride:** `24` hours (`stride_hours = 24`), yielding `219` non-overlapping 24-hour forecast windows (`5,256` hourly predictions) in Validation and `219` windows (`5,256` predictions) in Test.
- **Historical Context Policy:** At each forecast origin `t`, models receive only `history_df[timestamp <= t]`. History before `val_start` or `test_start` is permitted as inference context because it would genuinely be available at origin `t`.
- **Target Boundary Policy:** Every evaluated target timestamp `t + 1h .. t + 24h` must fall strictly inside `[split_start, split_end]`. Origins with incomplete 24-hour target horizons or `< 168` hours of history are explicitly counted in `excluded_origins`.

## 3. Model Selection & Untouched Test Evaluation
- All model selection and early-stopping decisions use **Validation** backtesting only.
- After selection, `DirectLightGBMForecaster` is refitted on `train + validation` (`target_timestamp <= val_end`, using median early-stopping iteration) and evaluated **once** on the untouched **Test** split.

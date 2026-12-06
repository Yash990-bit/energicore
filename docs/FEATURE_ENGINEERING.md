# Feature Engineering Specification

All feature transformations are implemented in `src/energicore/features/` and validated before model training.

## 1. Origin-Anchored Lag Features (`lag_features.py`)
Computed strictly at forecast origin `t` (using observations `<= t`):
- `origin_value`: `y[t]` — latest observed hourly system-total demand (`kWh`).
- `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`: short-term intraday momentum and level.
- `lag_24`, `lag_48`, `lag_72`: 1-day, 2-day, and 3-day diurnal persistence (`ACF(24h) = 0.9888`).
- `lag_168`: 1-week seasonal persistence (`ACF(168h) = 0.9689`).

## 2. Causal Rolling Features (`rolling_features.py`)
Computed over `[t - w + 1, t]` at forecast origin `t` for `w in [6, 12, 24, 48, 168]`:
- `roll_mean_{w}`: captures recent load level and consumer-onboarding regime shifts.
- `roll_std_{w}`: captures recent demand volatility.
- `roll_min_{w}`, `roll_max_{w}`: captures recent trough and peak bounds.

## 3. Target-Timestamp Calendar Features (`calendar_features.py`)
Known in advance for any target timestamp `t + h` (`h = 1..24`):
- Integer calendar: `target_hour`, `target_dayofweek`, `target_dayofmonth`, `target_month`, `target_quarter`, `target_dayofyear`, `target_is_weekend`, `target_is_weekday`.
- Cyclical encodings: `target_hour_sin/cos` (period 24h), `target_dow_sin/cos` (period 7d), `target_doy_sin/cos` (period 365.25d).
- No holiday features are included because no verified Portuguese holiday calendar is present.

## 4. Leakage Safeguards (`feature_validation.py` & `feature_pipeline.py`)
- Lag and rolling features never access `t + 1` or later.
- Direct horizon datasets (`horizon = 1..24`) align every row with `origin_timestamp` and `target_timestamp = origin + h hours`.
- Training split filtering enforces `target_timestamp <= train_end` (not merely `origin_timestamp <= train_end`) so no validation or test target ever leaks into training.

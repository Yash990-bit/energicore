# Data Processing Decisions

1. **Interval-Ending Hourly Grouping (`closed='right', label='left'`):**
   The raw dataset spans `2011-01-01 00:15:00` to `2015-01-01 00:00:00` (`140,256` rows = `35,064 × 4`). In power-meter convention, `00:15`, `00:30`, `00:45`, and `01:00` are the four 15-minute intervals of the `00:00` hour. Grouping with interval-ending alignment yields `35,064` complete 4-observation hours with zero artificial boundary truncation.

2. **Unit Semantics (`kW` → `kWh` via `mean`):**
   UCI documents raw values as `kW` per 15-minute interval, noting that dividing by `4` converts to `kWh`. For a complete 1-hour window of 4 readings, `sum(kW / 4) == mean(kW)`. Using `mean(kW)` preserves exact `kWh` equivalence for complete hours and avoids under-counting if an incomplete hour ever occurs.

3. **Leading-Zero Onboarding Flagging (`NOT_YET_ACTIVE`):**
   `212` consumers begin with long sequences of `0.0` kW before their first positive reading. Dropping them would discard valid later history; imputing them would fabricate consumption. We preserve the values and tag them with `quality_flag = 'NOT_YET_ACTIVE'`.

4. **Outlier Flagging Without Deletion (`OUTLIER_FLAGGED`):**
   Electricity demand has legitimate peaks. We flag anomalies only when both a per-consumer IQR fence (`3.0 * IQR`) and a past-only 24-hour rolling MAD (`z > 5.0`) trigger, while preserving the raw reading.

5. **Chronological Splitting (No Temporal Leakage):**
   Splits are computed strictly on unique sorted hourly timestamps (`70%` train / `15%` validation / `15%` test) with explicit assertions verifying `train_end < val_start` and `val_end < test_start`. No scalers or imputers are fit in Phase 1.

# Model Experiments

## 1. Classical Baselines (`baseline`)
All baselines use strictly causal history (`<= origin_timestamp`):
- `naive`: Persistence of the latest observed value `y[t]`.
- `seasonal_naive_24h`: Corresponding hour from previous day (`y[t + h - 24h]`).
- `seasonal_naive_168h`: Corresponding hour from previous week (`y[t + h - 168h]`).
- `moving_average_{6,12,24,168}h`: Trailing `W`-hour mean up to `t`.

## 2. Direct Multi-Horizon LightGBM (`lightgbm_direct`)
- **Architecture:** 24 independent `lightgbm.LGBMRegressor` models (`h = 1..24`) trained on `44` causal features (`origin_value`, 9 lags, 20 rolling stats, 14 target-timestamp calendar/cyclical features).
- **Training & Early Stopping:** Fitted on `train` (`target_timestamp <= 2013-10-19T15:00:00`) with early stopping (`50` rounds) on `validation` (`2013-10-19T16:00:00` .. `2014-05-26T19:00:00`).
- **Final Refit:** Refitted on `train + validation` (`target_timestamp <= 2014-05-26T19:00:00`) using the median best iteration before untouched `test` evaluation.
- **Training Duration:** `23.67s` (refit).

## 3. TimesFM 2.5 Pretrained Foundation Model (`timesfm_2p5_200m`)
- **Checkpoint:** `google/timesfm-2.5-200m-pytorch` (`timesfm==3.0.2`, `torch==2.15.0`).
- **Inference Mode:** **Zero-shot pretrained inference only** (no fine-tuning). Context length = `512` hours, horizon = `24` hours.
- **Platform Note (macOS Apple Silicon):** Executed in an isolated subprocess (`python -m energicore.forecasting.timesfm_model`) to avoid `libomp` shared-library collisions between `lightgbm` and `torch` on `arm64`.
- **Omitted Optional Models:** XGBoost was omitted because LightGBM + TimesFM 2.5 already provide strong GBDT vs foundation-model comparisons without adding redundant dependencies.

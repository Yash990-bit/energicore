# EnergiCore Phase 7 Methodology

## Chronological 4-Way Splitting & Leakage Prevention

For each external dataset, observations are partitioned strictly chronologically with `24h` horizon gaps between adjacent splits (`Train -> 24h gap -> Validation -> 24h gap -> Calibration -> 24h gap -> Test`):
- **Train (60%):** Model fitting (`lightgbm_direct`), peak-risk quantiles (`0.75`, `0.90`, `0.97`), and drift reference distributions.
- **Validation (15%):** Early stopping for `lightgbm_direct`.
- **Calibration (10%):** Horizon-specific split-conformal residual quantiles (`calibrate_horizon_conformal`) with finite-sample quantile selection.
- **Test (15%):** Untouched holdout evaluation for point accuracy, uncertainty coverage, peak detection, and natural distribution shift.

## Evaluation Modes
- **Mode A (Direct Transfer):** Raw UCI-trained `lightgbm_direct` (`kWh` on 370 consumers) is documented as non-transferable in raw units to `MW`-scale national/BA grids without target rescaling.
- **Mode B (External Training):** `lightgbm_direct` and parameter-free baselines (`naive`, `seasonal_naive_24h`, `seasonal_naive_168h`, `moving_average_24h`) are trained/evaluated on each external dataset.
- **Zero-Shot Foundation Model:** `timesfm_2p5_200m` is evaluated zero-shot in an isolated subprocess (`timesfm_model.py`) preserving macOS `arm64` OpenMP safety.

## Metrics & Statistical Comparison
- **Point Metrics:** `MAE`, `RMSE`, `WAPE (%)`, `sMAPE (%)`, `Bias`, plus scale-free `MASE (24h)` and `RMSSE (24h)` relative to in-sample training seasonal naive diffs.
- **Paired Block Bootstrap:** `paired_block_bootstrap` (`block_size=24`, `n_boot=500`) computes 95% confidence intervals for paired MAE differences without assuming i.i.d. hourly residuals.
- **Uncertainty Metrics:** `PICP`, `MPIW`, `NMPIW`, `Interval Score`, `Calibration Error`, and training-quantile regime coverage.

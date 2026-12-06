# Phase 5 Methodology — Split-Conformal Prediction & Uncertainty Metrics

## 1. Horizon-Specific Split-Conformal Prediction
- **Calibration Split:** `validation_forecasts.parquet` (`219` origins × `24` horizons, `2013-10-19T16:00:00` → `2014-05-26T19:00:00`), strictly preceding `test_forecasts.parquet`.
- **Finite-Sample Quantile Convention:** For \(n\) calibration residuals \(r_{1,h}, \ldots, r_{n,h} = |y_{i,h} - \hat{y}_{i,h}|\) at horizon \(h\) and nominal coverage \(1 - \alpha \in \{0.80, 0.90, 0.95\}\), we compute the \(k\)-th order statistic where:
  \[
  k = \min\!\left(n,\ \max\!\left(1,\ \lceil (n + 1)(1 - \alpha) \rceil\right)\right)
  \]
- **Nonnegative Bounds:** \(L_{t+h} = \max(0, \hat{y}_{t+h} - q_h)\), \(U_{t+h} = \hat{y}_{t+h} + q_h\).

## 2. Evaluation Metrics
- **PICP:** Empirical fraction of actuals inside \([L, U]\).
- **MPIW / NMPIW:** Mean interval width and width normalized by `max(y_true) - min(y_true)`.
- **Interval Score:** \((U - L) + \frac{2}{\alpha}(L - y)\mathbf{1}(y < L) + \frac{2}{\alpha}(y - U)\mathbf{1}(y > U)\).
- **Calibration Error:** \(|\text{PICP} - (1 - \alpha)|\).

## 3. Limitations
- Standard split-conformal prediction assumes exchangeability between calibration and test residuals. Seasonal level shifts between Validation (Oct 2013–May 2014) and Test (May–Dec 2014) reduce empirical test coverage below nominal levels.

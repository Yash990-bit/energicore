# Model Evaluation Report

**Evaluation Schedule:** Rolling-origin backtesting (`stride = 24h`, `horizon = 24h`)  
**Sample Size:** `219` origins × `24` hours = `5,256` predictions per split (`0` excluded origins)  
**Target Unit:** `kWh` (hourly system-total demand)

## 1. Validation Split Results (`2013-10-19T16:00:00` → `2014-05-26T19:00:00`)

| Model | MAE (kWh) | RMSE (kWh) | WAPE (%) | sMAPE (%) | Bias (kWh) | Inference (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `timesfm_2p5_200m` | **5,353.30** | 11,117.51 | **2.65%** | **2.83%** | -250.38 | 35.33 |
| `lightgbm_direct` | 6,694.91 | **10,808.40** | 3.32% | 3.53% | -2,091.39 | 8.42 |
| `seasonal_naive_24h` | 7,001.60 | 14,172.75 | 3.47% | 3.73% | 118.33 | 3.05 |
| `seasonal_naive_168h` | 8,864.20 | 15,673.98 | 4.40% | 4.32% | 743.09 | 3.21 |
| `moving_average_24h` | 53,713.29 | 58,657.85 | 26.63% | 27.90% | 118.33 | — |
| `naive` | 57,649.48 | 80,012.84 | 28.59% | 28.61% | 52,727.92 | 7.00 |

## 2. Untouched Test Split Results (`2014-05-26T20:00:00` → `2014-12-31T23:00:00`)

| Model | MAE (kWh) | RMSE (kWh) | WAPE (%) | sMAPE (%) | Bias (kWh) | Inference (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `timesfm_2p5_200m` | **7,540.68** | 12,588.90 | **3.14%** | **3.15%** | -824.42 | 33.69 |
| `lightgbm_direct` | 7,922.17 | **11,405.70** | 3.29% | 3.32% | 417.81 | 8.52 |
| `seasonal_naive_24h` | 8,799.64 | 14,289.52 | 3.66% | 3.75% | 29.17 | 4.20 |
| `seasonal_naive_168h` | 14,951.51 | 23,770.56 | 6.22% | 5.69% | 665.93 | — |
| `moving_average_12h` | 74,561.50 | 102,149.62 | 31.00% | 31.47% | 58,644.49 | — |
| `naive` | 81,850.24 | 112,489.50 | 34.03% | 33.68% | 75,483.05 | 2.62 |

## 3. Model Selection & Key Takeaways
- **Validation Winner (MAE/WAPE):** `timesfm_2p5_200m` (`2.65%` val WAPE, `3.14%` test WAPE) with zero task-specific training.
- **Best RMSE & Production Efficiency:** `lightgbm_direct` achieves the lowest RMSE on both Validation (`10,808.40 kWh`) and Test (`11,405.70 kWh`), runs 4× faster at inference (`8.52s` vs `33.69s`), and requires no PyTorch runtime.
- **Generated Charts:**
  - [11_model_comparison_bar.png](file:///Users/yashraghubanshi/Desktop/energicore/reports/figures/11_model_comparison_bar.png)
  - [12_horizon_wise_mae_rmse.png](file:///Users/yashraghubanshi/Desktop/energicore/reports/figures/12_horizon_wise_mae_rmse.png)
  - [13_actual_vs_predicted_and_residuals.png](file:///Users/yashraghubanshi/Desktop/energicore/reports/figures/13_actual_vs_predicted_and_residuals.png)

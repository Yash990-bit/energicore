# EnergiCore Phase 7 Final Report — External Validation, Operational Readiness & Decision-Support Evaluation

## 1. Executive Summary

Phase 7 (`main` @ `7ec7bd7`) validates EnergiCore's forecasting, uncertainty quantification, peak-load intelligence, and observability stack on **two independent public electricity-demand datasets** (`opsd_de_load` and `eia930_erco_load`) using strictly chronological 4-way splits (`Train -> 24h gap -> Validation -> 24h gap -> Calibration -> 24h gap -> Test`), controlled simulated stress tests, deterministic operational decision-support scenarios, and bounded-cardinality observability integration.

## 2. Dataset Sources & Manifests (`reports/phase_7/dataset_manifests/`)

| Dataset ID | Publisher & License | Series & Geography | Period | Observations | Missing |
| --- | --- | --- | --- | ---: | ---: |
| `opsd_de_load` | Open Power System Data (`CC-BY-4.0`) | `DE_load_actual_entsoe_transparency` (Germany, `MW`) | `2015-01-01 00:00:00` – `2020-09-30 23:00:00` | `50,400` | `0` |
| `eia930_erco_load` | U.S. EIA (`Public Domain`) | `ERCO` (ERCOT Texas, USA, `MW`) | `2023-01-01 07:00:00` – `2025-01-01 06:00:00` | `17,544` | `0` |

Raw files are stored under `data/external/` (gitignored).

## 3. Cross-Dataset Forecasting Results (`reports/phase_7/cross_dataset_benchmark.json`)

- **Mode A (Direct Transfer):** Raw UCI-trained `lightgbm_direct` (`kWh`, 370-consumer aggregate) is incompatible with `MW`-scale national/BA grids without target rescaling and is documented as non-transferable in raw units.
- **Mode B (External Training) & Zero-Shot TimesFM 2.5 (`timesfm_2p5_200m`, isolated subprocess):**

| Dataset | Model | Mode | Samples | MAE (MW) | RMSE (MW) | WAPE (%) | sMAPE (%) | MASE (24h) | RMSSE (24h) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `opsd_de_load` | `lightgbm_direct` | Mode B | `7,536` | **`1493.0716`** | `2199.0882` | **`2.7913`** | `2.8097` | `0.3307` | `0.3143` |
| `opsd_de_load` | `seasonal_naive_168h` | Baseline | `7,536` | `2393.2907` | `4092.1403` | `4.4742` | `4.5716` | `0.5301` | `0.5848` |
| `opsd_de_load` | `timesfm_2p5_200m` | Zero-Shot | `7,536` | `3020.9833` | `4482.0618` | `5.6477` | `5.6278` | `0.6691` | `0.6405` |
| `opsd_de_load` | `seasonal_naive_24h` | Baseline | `7,536` | `4057.123` | `6146.5394` | `7.5847` | `7.7889` | `0.8986` | `0.8784` |
| `opsd_de_load` | `moving_average_24h` | Baseline | `7,536` | `7462.0821` | `9012.0579` | `13.9502` | `14.1776` | `1.6528` | `1.2879` |
| `opsd_de_load` | `naive` | Baseline | `7,536` | `10259.4005` | `12613.6013` | `19.1797` | `20.1359` | `2.2723` | `1.8026` |
| `eia930_erco_load` | `timesfm_2p5_200m` | Zero-Shot | `2,592` | **`1883.1442`** | `2566.6426` | **`3.7281`** | `3.7583` | `0.7777` | `0.7435` |
| `eia930_erco_load` | `seasonal_naive_24h` | Baseline | `2,592` | `1938.9942` | `2750.6795` | `3.8386` | `3.8501` | `0.8008` | `0.7968` |
| `eia930_erco_load` | `lightgbm_direct` | Mode B | `2,592` | `2060.7879` | `2816.8513` | `4.0797` | `4.0482` | `0.8511` | `0.8159` |
| `eia930_erco_load` | `seasonal_naive_168h` | Baseline | `2,592` | `4014.2785` | `5218.5438` | `7.947` | `7.7266` | `1.6578` | `1.5116` |
| `eia930_erco_load` | `moving_average_24h` | Baseline | `2,592` | `5143.4297` | `6475.0151` | `10.1824` | `9.9214` | `2.1241` | `1.8756` |
| `eia930_erco_load` | `naive` | Baseline | `2,592` | `5950.0849` | `8009.2133` | `11.7794` | `11.5297` | `2.4573` | `2.32` |

- **Paired Block Bootstrap (`block_size=24`, `n_boot=500`):**
  - On `opsd_de_load`, `lightgbm_direct` outperforms `seasonal_naive_24h` (`mean_diff = -2564.0514 MW`, 95% CI `[-2928.239, -2206.6371]`) and `timesfm_2p5_200m` (`diff = +1527.9117 MW`, 95% CI `[1298.8977, 1773.8066]`).
  - On `eia930_erco_load`, `timesfm_2p5_200m` has the lowest descriptive MAE (`-177.6437 MW` vs `lightgbm_direct`), while the 95% CI (`[-352.3628, 11.2722]`) spans zero due to seasonal transition variance (`108` test origins).

## 4. Distribution Shift & Robustness (`reports/phase_7/robustness_evaluation.json`)

- **Natural Distribution Shift (Test vs Train):**
  - `opsd_de_load`: `WARNING` (`PSI = 0.1321`, `KS = 0.1252`, `p = 0.0`).
  - `eia930_erco_load`: `DRIFT_DETECTED` (`PSI = 0.3208`, `KS = 0.1479`, `p = 0.0`), explaining LightGBM's `-809.3669 MW` autumn/winter transition bias on ERCOT.
- **Controlled Simulated Stress Tests (`SIMULATED_STRESS_TEST`, 15 origins/dataset):**
  - `lightgbm_direct` reports `SAFE_FAILURE_ALL_ORIGINS` on `missing_1pct`, `missing_5pct`, `missing_10pct`, `missing_block_6h`, `missing_block_24h`, and `delayed_input_6h`. This represents **safe failure** (raising and catching validation errors rather than emitting corrupted forecasts), **not** graceful recovery or continued forecast availability.
  - Under `+20%` level shift (`demand_shift_plus_20pct`), LightGBM MAE degrades `+347.26%` (OPSD) and `+416.64%` (ERCOT); under `5%` Gaussian noise, MAE changes `-0.68%` (OPSD) and `+0.60%` (ERCOT).

## 5. Peak-Load & External Uncertainty (`peak_evaluation.json`, `external_uncertainty_evaluation.json`)

- **90% Split-Conformal Calibration (fit strictly on chronological `calibration` split):** External conformal intervals were evaluated, with model- and dataset-dependent empirical coverage:
  - `opsd_de_load` (`209` calibration origins): `lightgbm_direct` `82.21%` (undercoverage, err `0.0779`, MPIW `4683.4463 MW`), `timesfm_2p5_200m` `89.90%` (close to nominal, err `0.001`, MPIW `14619.5863 MW`), `seasonal_naive_24h` `95.93%` (overcoverage, err `0.0593`, MPIW `25217.4167 MW`).
  - `eia930_erco_load` (`72` calibration origins): `lightgbm_direct` `87.69%` (below nominal, err `0.0231`, MPIW `8547.8108 MW`), `timesfm_2p5_200m` `90.78%` (close to nominal, err `0.0078`, MPIW `8948.5677 MW`), `seasonal_naive_24h` `92.86%` (above nominal, err `0.0286`, MPIW `10060.0833 MW`).
- **Peak Evaluation:**
  - `opsd_de_load`: `lightgbm_direct` peak magnitude MAE `1627.8907 MW`, timing MAE `1.2389h`, elevated-peak F1 `0.5333`, mean alert lead time `13.1667h`, peak interval coverage `0.828`.
  - `eia930_erco_load`: `timesfm_2p5_200m` peak timing MAE `2.0278h` (`lightgbm_direct` `2.8796h`); test split (`Sep–Dec 2024`) contained zero `HIGH`/`CRITICAL` summer-peak days, so elevated-peak F1 is **unavailable / not validated** (`elevated_peak_f1 = null`).

## 6. Decision Support, Observability, Deployment & Tests

- **Decision Support (`decision_support_evaluation.json`):** `deterministic_decision_support_simulation` (`human_operator_validation: false`), `all_scenarios_passed: true` across Scenarios A–E and all 9 dimensions, with `autonomous_control_issued: false`. Passing these deterministic scenarios is **not** evidence of real human operator effectiveness.
- **Observability & API:** Bounded Phase 7 metrics (`energicore_external_validation_runs_total`, `energicore_external_validation_duration_seconds`) and 6 read-only `/validation/*` endpoints verified.
- **Deployment (`deployment_validation.json`):** Static config validation `PASS`; live Docker Compose runtime `DEFERRED` (Docker Compose CLI/daemon unavailable locally).
- **Regression Suite:** `.venv/bin/pytest --cov=energicore --cov-report=term-missing` exited `0`: **93 passed, 0 failed** in `35.34s`, **87% coverage** (`4,332` statements, `578` missed).

## 7. Known Limitations & Deferred Work

1. **Docker Runtime Execution (`DEFERRED`):** Container build and Compose runtime remain untested locally.
2. **Human Operator Validation:** Decision-support evaluation is deterministic simulation only (`human_operator_validation: false`).
3. **Raw Cross-Scale Direct Transfer:** Raw UCI-trained `lightgbm_direct` (`kWh`) is not directly transferable to `MW` regional grids without target normalization.
4. **Missing-Data Resilience:** `lightgbm_direct` fails safely on missing lag inputs rather than imputing, prioritizing safety over silent fallback.

# EnergiCore Phase 7 Robustness & Distribution Shift

## Natural Distribution Shift vs. Controlled Stress Tests

Phase 7 strictly separates **natural historical distribution shifts** from **simulated stress-test perturbations**:

1. **Natural Distribution Shift (`detect_feature_drift`):**
   - Evaluates Population Stability Index (`PSI`) and two-sample Kolmogorov-Smirnov (`KS`) statistics comparing each dataset's untouched `test` split against its `train` reference split.
   - Distinguishes population/composition shifts (e.g., UCI `active_consumer_count`) from target demand distribution shifts (`demand`) and model error degradation (`monitor_model_performance`).

2. **Controlled Simulated Stress Tests (`src/energicore/evaluation/robustness.py`):**
   - Every scenario is explicitly tagged `scenario_type: "SIMULATED_STRESS_TEST"` and evaluated over `15` test origins per dataset:
     - Random missingness: `missing_1pct`, `missing_5pct`, `missing_10pct`
     - Contiguous missing/delayed blocks: `missing_block_6h`, `missing_block_24h`, `delayed_input_6h`
     - Demand regime perturbations: `demand_shift_plus_20pct`, `synthetic_peak_spike`, `gaussian_noise_5pct`
   - Distinguishes **safe failures** (`failed_origins_safely_caught` where an exception is raised and logged cleanly without emitting corrupted forecasts) from **degraded forecasts** (where missingness or level shifts inflate MAE/WAPE).

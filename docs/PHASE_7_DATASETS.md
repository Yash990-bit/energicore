# EnergiCore Phase 7 External Datasets & Provenance

## Selected External Datasets

### 1. Open Power System Data (`opsd_de_load`)
- **Publisher:** Open Power System Data (OPSD)
- **Source URL:** `https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv`
- **License:** CC-BY-4.0
- **Series:** `DE_load_actual_entsoe_transparency` (Germany national transmission grid load)
- **Frequency & Unit:** `1h`, `MW` (hourly mean power)
- **Timezone & DST:** Normalized to UTC (`utc_timestamp`); `cet_cest_timestamp` used to verify spring-forward (23h) and fall-back (25h) CET/CEST transitions.
- **Period & Size:** `2015-01-01 00:00:00` to `2020-09-30 23:00:00` (`50,400` hourly observations, `0` missing values after trimming inactive boundary NaNs).

### 2. U.S. EIA-930 Hourly Electric Grid Monitor (`eia930_erco_load`)
- **Publisher:** U.S. Energy Information Administration (EIA)
- **Source URLs:** `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{2023,2024}_{Jan_Jun,Jul_Dec}.csv`
- **License:** U.S. Government Work (Public Domain; attribution to EIA)
- **Series:** `ERCO` (ERCOT Balancing Authority, Texas, USA)
- **Frequency & Unit:** `1h`, `MW` (hourly demand, hour-ending UTC convention via `UTC Time at End of Hour`)
- **Timezone & DST:** Normalized to UTC; `Hour Number == 25` fall-back DST rows handled deterministically without duplicate UTC timestamps.
- **Period & Size:** `2023-01-01 07:00:00` to `2025-01-01 06:00:00` (`17,544` hourly observations, `0` missing values).

## Data Governance & Limitations
- Raw external files are stored under `data/external/` (gitignored) and never committed to Git.
- Machine-readable manifests with SHA-256 checksums are stored in `reports/phase_7/dataset_manifests/`.
- `opsd_de_load` and `eia930_erco_load` operate at GW-scale (`MW`), whereas the original UCI `LD2011_2014` dataset represents an anonymized 370-consumer aggregate (`kWh`). Scale-free metrics (`WAPE`, `sMAPE`, `MASE`, `RMSSE`) are required for cross-dataset comparisons.

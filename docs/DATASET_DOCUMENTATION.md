# Dataset Documentation — UCI ElectricityLoadDiagrams20112014

## Provenance & Attribution
- **Name:** ElectricityLoadDiagrams20112014
- **Creator:** Artur Trindade
- **Official Repository:** https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
- **Direct Download URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Archive Filename:** `LD2011_2014.txt.zip` (`261,335,609` bytes)
- **Archive SHA-256:** `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1`
- **Extracted File:** `LD2011_2014.txt` (`710,998,915` bytes)

## Original Format & Schema
- **Format:** Semicolon-separated (`;`) text file with decimal commas (`,`) and quoted strings.
- **Rows:** `140,256` 15-minute intervals.
- **Columns:** `371` (`1` unnamed timestamp column + `370` consumer series `MT_001` through `MT_370`).
- **Date Range:** `2011-01-01 00:15:00` to `2015-01-01 00:00:00` (1,461 days including 2012 leap year).

## Measurement Semantics
- Values are **kilowatts (kW)** of average power demand over each 15-minute interval.
- Per UCI documentation, dividing 15-minute kW values by `4` converts each 15-minute reading to **kWh**.

## Known Limitations & Characteristics
- **Leading Zeros (Onboarding):** `212` of `370` consumers start with `0.0` kW because they were connected after `2011-01-01` (median `35,040` intervals = 1 year; max `124,224` intervals).
- **DST Transitions:** Verified on Portugal DST transition dates (e.g., `2012-03-25` and `2012-10-28`): all days contain exactly `96` intervals with `0` missing or duplicate timestamps.
- **No Exogenous Features:** The raw dataset contains load series only (no weather, tariff, or consumer metadata).

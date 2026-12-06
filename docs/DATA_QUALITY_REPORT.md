# Data Quality Report Summary

The authoritative, machine-generated Phase 1 data quality reports are located at:
- Markdown report: [reports/data_quality/data_quality_report.md](file:///Users/yashraghubanshi/Desktop/energicore/reports/data_quality/data_quality_report.md)
- JSON report: [reports/data_quality/data_quality_report.json](file:///Users/yashraghubanshi/Desktop/energicore/reports/data_quality/data_quality_report.json)

## Verified Highlights
- **Overall Validation Status:** `WARNING` (`7 PASS`, `1 WARNING`, `0 FAIL`, `0 NOT_EVALUATED`)
- **Structural & Temporal:** `140,256` rows × `370` consumers, `100.0%` date coverage, `0` duplicate timestamps, `0` unexpected intervals, `0` explicit `NaN` values, `0` infinities, `0` negative values.
- **Leading Zeros (Single `WARNING`):** `212 / 370` consumers have leading zeros (`9,958,262` 15-min cells) representing pre-onboarding inactivity.
- **Outliers Flagged:** `37,334` 15-min cells across `88` consumers (`13,972` hourly tidy rows flagged as `OUTLIER_FLAGGED`); all original values preserved.

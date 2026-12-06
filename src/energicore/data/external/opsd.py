"""OPSD (Open Power System Data) 60-minute single-index dataset adapter."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from energicore.data.external.base import (
    BaseExternalAdapter,
    DatasetManifest,
    compute_file_sha256,
)
from energicore.data.external.validation import (
    normalize_hourly_series,
    validate_canonical_dataset,
)


class OPSDAdapter(BaseExternalAdapter):
    """Adapter for OPSD 60-minute single-index European electricity load series."""

    def acquire(self, raw_dir: Path, force: bool = False) -> list[Path]:
        raw_dir.mkdir(parents=True, exist_ok=True)
        local_name = str(self.config.get("local_filename", "opsd_time_series_60min_singleindex.csv"))
        dest = raw_dir / local_name
        if dest.exists() and not force:
            return [dest]

        url = str(self.config["source_url"])
        req = Request(url, headers={"User-Agent": "EnergiCore-Phase7/1.0"})
        with urlopen(req, timeout=120) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        return [dest]

    def load_canonical(
        self,
        raw_paths: list[Path],
    ) -> tuple[pd.DataFrame, DatasetManifest]:
        if not raw_paths:
            raise ValueError("OPSDAdapter requires at least one raw CSV path.")
        csv_path = raw_paths[0]
        if not csv_path.exists():
            raise FileNotFoundError(f"OPSD raw CSV not found: {csv_path}")

        usecols = ["utc_timestamp", "cet_cest_timestamp", self.series_id]
        raw_df = pd.read_csv(csv_path, usecols=lambda c: c in usecols)
        if self.series_id not in raw_df.columns:
            raise ValueError(f"Column {self.series_id!r} not found in {csv_path}")

        dst_info: dict[str, Any] = {}
        if "cet_cest_timestamp" in raw_df.columns:
            cet_dates = raw_df["cet_cest_timestamp"].astype(str).str.slice(0, 10)
            day_counts = cet_dates.value_counts()
            dst_info = {
                "spring_forward_23h_days": int((day_counts == 23).sum()),
                "fall_back_25h_days": int((day_counts == 25).sum()),
            }

        # Trim leading/trailing all-NaN stretches outside active series coverage
        valid_idx = raw_df[self.series_id].notna()
        if valid_idx.any():
            first_v = int(valid_idx.idxmax())
            last_v = int(valid_idx[::-1].idxmax())
            raw_df = raw_df.loc[first_v:last_v].copy()

        canonical, stats = normalize_hourly_series(
            raw_df,
            timestamp_col="utc_timestamp",
            value_col=self.series_id,
            series_id=self.series_id,
            unit=str(self.config.get("unit", "MW")),
            source=self.dataset_id,
            allow_negative=bool(self.config.get("allow_negative", False)),
        )
        validate_canonical_dataset(
            canonical,
            expected_frequency=str(self.config.get("frequency", "1h")),
            expected_unit=str(self.config.get("unit", "MW")),
            allow_negative=bool(self.config.get("allow_negative", False)),
        )

        manifest = DatasetManifest(
            dataset_id=self.dataset_id,
            series_id=self.series_id,
            source_url=str(self.config.get("source_url", "")),
            publisher=str(self.config.get("publisher", "Open Power System Data")),
            license=str(self.config.get("license", "CC-BY-4.0")),
            download_timestamp=datetime.now(timezone.utc).isoformat(),
            observation_start=str(canonical["timestamp"].min()),
            observation_end=str(canonical["timestamp"].max()),
            sampling_frequency=str(self.config.get("frequency", "1h")),
            measurement_unit=str(self.config.get("unit", "MW")),
            timezone="UTC",
            aggregation_level=str(self.config.get("aggregation_level", "national_transmission_grid")),
            geography=str(self.config.get("geography", "")),
            n_observations=stats["n_observations"],
            n_finite_observations=stats["n_finite_observations"],
            missing_value_count=stats["missing_value_count"],
            missing_timestamp_count=stats["missing_timestamp_count"],
            duplicate_count=stats["duplicate_count"],
            invalid_value_count=stats["invalid_value_count"],
            cleaning_operations=stats["cleaning_operations"] + ["trimmed_leading_trailing_inactive_nans"],
            checksum_sha256=compute_file_sha256(csv_path),
            notes={
                "local_timezone_reference": str(self.config.get("local_timezone_reference", "Europe/Berlin")),
                "dst_transitions": dst_info,
            },
        )
        return canonical, manifest

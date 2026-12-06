"""Validation checks for engineered feature matrices and target alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureValidationResult:
    """Summary of feature validation checks."""

    valid: bool
    row_count: int
    feature_count: int
    null_count: int
    infinite_count: int
    duplicate_columns: int
    non_numeric_columns: list[str]
    messages: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "row_count": self.row_count,
            "feature_count": self.feature_count,
            "null_count": self.null_count,
            "infinite_count": self.infinite_count,
            "duplicate_columns": self.duplicate_columns,
            "non_numeric_columns": self.non_numeric_columns,
            "messages": self.messages,
        }


def validate_feature_matrix(
    X: pd.DataFrame,
    allow_nulls: bool = False,
) -> FeatureValidationResult:
    """Verify feature matrix has no NaNs (unless allowed), no infinities, no duplicate columns, and numeric dtypes."""
    messages: list[str] = []
    dup_cols = int(X.columns.duplicated().sum())
    if dup_cols > 0:
        messages.append(f"Found {dup_cols} duplicate feature column(s).")

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        messages.append(f"Found non-numeric feature columns: {non_numeric}")

    null_count = int(X.isna().sum().sum())
    if null_count > 0 and not allow_nulls:
        messages.append(f"Found {null_count} null value(s) in feature matrix.")

    numeric_df = X.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(numeric_df.to_numpy(dtype=np.float64, copy=False)).sum())
    if inf_count > 0:
        messages.append(f"Found {inf_count} infinite value(s) in feature matrix.")

    valid = (dup_cols == 0) and (len(non_numeric) == 0) and (inf_count == 0) and (allow_nulls or null_count == 0)
    return FeatureValidationResult(
        valid=valid,
        row_count=int(len(X)),
        feature_count=int(X.shape[1]),
        null_count=null_count,
        infinite_count=inf_count,
        duplicate_columns=dup_cols,
        non_numeric_columns=non_numeric,
        messages=messages,
    )

"""Reusable data quality check primitives with PASS/WARNING/FAIL/NOT_EVALUATED statuses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class CheckStatus(str, Enum):
    """Standardized status levels for data quality checks."""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True)
class QualityCheckResult:
    """Interpretable outcome of a single data quality check."""

    name: str
    category: str
    status: CheckStatus
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


def summarize_check_statuses(checks: list[QualityCheckResult]) -> dict[str, int]:
    """Count checks by status."""
    counts = {status.value: 0 for status in CheckStatus}
    for chk in checks:
        counts[chk.status.value] += 1
    return counts


def overall_validation_status(checks: list[QualityCheckResult]) -> CheckStatus:
    """Compute overall status: FAIL if any FAIL, else WARNING if any WARNING, else PASS."""
    statuses = {chk.status for chk in checks}
    if CheckStatus.FAIL in statuses:
        return CheckStatus.FAIL
    if CheckStatus.WARNING in statuses:
        return CheckStatus.WARNING
    if CheckStatus.PASS in statuses:
        return CheckStatus.PASS
    return CheckStatus.NOT_EVALUATED

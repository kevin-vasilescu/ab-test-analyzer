"""Analysis configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


class DataError(ValueError):
    """Raised for invalid input data or configuration."""


@dataclass(frozen=True)
class Config:
    """Validated analysis settings.

    Attributes:
        control: Control label; chosen automatically when None.
        primary: Primary metric; first metric column when None.
        guardrails: Metric name to harmful direction ("down" or "up").
        alpha: Significance level in (0, 0.5).
        power: Desired power in (0.5, 1).
        correction: holm, bonferroni, bh or none.
        srm_alpha: SRM threshold in (0, 0.5).
        split: Expected share per variant; equal when None.
        mde: Relative effect of interest for the FLAT verdict.
        planned_n: Planned users per variant.
        cuped: Apply CUPED to the primary metric using pre_<metric>.
        min_n_warning: Warn below this many users in a variant.
        min_events_warning: Warn below this many events (binary metrics).
    """

    control: str | None = None
    primary: str | None = None
    guardrails: Mapping[str, str] = field(default_factory=dict)
    alpha: float = 0.05
    power: float = 0.8
    correction: str = "holm"
    srm_alpha: float = 0.001
    split: Mapping[str, float] | None = None
    mde: float | None = None
    planned_n: int | None = None
    cuped: bool = False
    min_n_warning: int = 100
    min_events_warning: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 0.5:
            raise DataError("alpha must be in (0, 0.5)")
        if not 0.5 < self.power < 1:
            raise DataError("power must be in (0.5, 1)")
        if not 0 < self.srm_alpha < 0.5:
            raise DataError("srm_alpha must be in (0, 0.5)")
        if self.correction not in {"holm", "bonferroni", "bh", "none"}:
            raise DataError("correction must be one of: holm, bonferroni, bh, none")
        if self.mde is not None and self.mde <= 0:
            raise DataError("mde must be > 0")
        if self.planned_n is not None and self.planned_n <= 0:
            raise DataError("planned_n must be > 0")
        bad = [d for d in self.guardrails.values() if d not in {"up", "down"}]
        if bad:
            raise DataError("guardrail direction must be 'up' or 'down'")
        if self.split is not None and abs(sum(self.split.values()) - 1) > 1e-9:
            raise DataError("split shares must sum to 1")

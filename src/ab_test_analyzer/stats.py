"""Two-sample tests and confidence intervals (normal approximation)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

_NORMAL = NormalDist()


@dataclass(frozen=True)
class TestResult:
    """Outcome of a two-sample comparison (treatment minus control)."""

    __test__ = False

    test: str
    diff: float
    relative_lift: float | None
    z: float | None
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    rel_ci_low: float | None
    rel_ci_high: float | None


def p_value_from_z(z: float) -> float:
    """Return the two-sided p-value for a standard normal statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def diff_confidence_interval(diff: float, se: float, alpha: float) -> tuple[float, float] | None:
    """Return the (1 - alpha) Wald interval, or None when the standard error is 0."""
    if se <= 0:
        return None
    z_crit = _NORMAL.inv_cdf(1 - alpha / 2)
    return diff - z_crit * se, diff + z_crit * se


def _assemble(
    test: str, diff: float, baseline: float, se_test: float, se_ci: float, alpha: float
) -> TestResult:
    z = diff / se_test if se_test > 0 else None
    p_value = p_value_from_z(z) if z is not None else None
    ci = diff_confidence_interval(diff, se_ci, alpha)
    positive = baseline > 0
    rel = diff / baseline if positive else None
    rel_ci = (ci[0] / baseline, ci[1] / baseline) if ci is not None and positive else None
    return TestResult(
        test=test,
        diff=diff,
        relative_lift=rel,
        z=z,
        p_value=p_value,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        rel_ci_low=rel_ci[0] if rel_ci else None,
        rel_ci_high=rel_ci[1] if rel_ci else None,
    )


def two_proportion_test(
    n_control: int, x_control: int, n_treatment: int, x_treatment: int, alpha: float = 0.05
) -> TestResult:
    """Pooled two-proportion z-test with an unpooled Wald confidence interval.

    Args:
        n_control: Users in control.
        x_control: Conversions in control.
        n_treatment: Users in treatment.
        x_treatment: Conversions in treatment.
        alpha: Significance level; the interval has level 1 - alpha.

    Returns:
        The test result. The relative interval divides the absolute interval by
        the control rate and ignores uncertainty in that rate (approximation).
    """
    p_c = x_control / n_control
    p_t = x_treatment / n_treatment
    pooled = (x_control + x_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treatment))
    se = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    return _assemble("two-proportion z", p_t - p_c, p_c, se_pool, se, alpha)


def welch_test(
    n_control: int,
    mean_control: float,
    sd_control: float | None,
    n_treatment: int,
    mean_treatment: float,
    sd_treatment: float | None,
    alpha: float = 0.05,
    label: str = "Welch z",
) -> TestResult:
    """Welch test using the normal approximation.

    Args:
        n_control: Users in control.
        mean_control: Control mean.
        sd_control: Control sample standard deviation (ddof=1), None if n < 2.
        n_treatment: Users in treatment.
        mean_treatment: Treatment mean.
        sd_treatment: Treatment sample standard deviation (ddof=1), None if n < 2.
        alpha: Significance level.
        label: Name of the test in reports.

    Returns:
        The test result; z, p-value and intervals are None when undefined.
    """
    diff = mean_treatment - mean_control
    if n_control < 2 or n_treatment < 2 or sd_control is None or sd_treatment is None:
        return _assemble(label, diff, mean_control, 0.0, 0.0, alpha)
    se = math.sqrt(sd_control**2 / n_control + sd_treatment**2 / n_treatment)
    return _assemble(label, diff, mean_control, se, se, alpha)

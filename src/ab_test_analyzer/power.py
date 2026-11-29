"""Sample-size planning and minimum detectable effects."""

from __future__ import annotations

import math
from statistics import NormalDist

_NORMAL = NormalDist()


def _ceil(value: float) -> int:
    return math.ceil(round(value, 9))


def _z_sum(alpha: float, power: float, variants: int, bonferroni: bool) -> float:
    a = alpha / (variants - 1) if bonferroni and variants > 2 else alpha
    return _NORMAL.inv_cdf(1 - a / 2) + _NORMAL.inv_cdf(power)


def sample_size_binary(
    baseline: float,
    mde: float,
    relative: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    variants: int = 2,
    bonferroni: bool = False,
) -> int:
    """Users needed per variant for a binary metric.

    Args:
        baseline: Control conversion rate in (0, 1).
        mde: Minimum effect of interest, relative or absolute.
        relative: Whether mde is relative to the baseline.
        alpha: Significance level.
        power: Desired power.
        variants: Number of variants including control.
        bonferroni: Divide alpha by the number of treatments.

    Returns:
        Users per variant, rounded up.

    Raises:
        ValueError: On out-of-range inputs.
    """
    p2 = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < baseline < 1 or not 0 < p2 < 1 or p2 == baseline:
        raise ValueError("baseline and baseline+effect must lie in (0, 1) and differ")
    zs = _z_sum(alpha, power, variants, bonferroni)
    return _ceil(zs**2 * (baseline * (1 - baseline) + p2 * (1 - p2)) / (p2 - baseline) ** 2)


def sample_size_mean(
    sd: float,
    mde: float,
    baseline: float | None = None,
    relative: bool = False,
    alpha: float = 0.05,
    power: float = 0.8,
    variants: int = 2,
    bonferroni: bool = False,
) -> int:
    """Users needed per variant for a continuous metric.

    Args:
        sd: Standard deviation of the metric.
        mde: Minimum effect of interest.
        baseline: Control mean, required when mde is relative.
        relative: Whether mde is relative to the baseline mean.
        alpha: Significance level.
        power: Desired power.
        variants: Number of variants including control.
        bonferroni: Divide alpha by the number of treatments.

    Returns:
        Users per variant, rounded up.

    Raises:
        ValueError: On out-of-range inputs.
    """
    if sd <= 0:
        raise ValueError("sd must be > 0")
    if relative:
        if baseline is None:
            raise ValueError("baseline is required for a relative mde")
        delta = mde * abs(baseline)
    else:
        delta = mde
    if delta == 0:
        raise ValueError("the effect must be non-zero")
    zs = _z_sum(alpha, power, variants, bonferroni)
    return _ceil(2 * sd**2 * zs**2 / delta**2)


def mde_binary(rate: float, n_control: int, n_treatment: int, alpha: float, power: float) -> float:
    """Approximate absolute minimum detectable effect at the current sample size."""
    zs = _z_sum(alpha, power, 2, False)
    return zs * math.sqrt(rate * (1 - rate) * (1 / n_control + 1 / n_treatment))


def mde_mean(sd: float, n_control: int, n_treatment: int, alpha: float, power: float) -> float:
    """Approximate absolute minimum detectable effect for a mean at the current n."""
    zs = _z_sum(alpha, power, 2, False)
    return zs * sd * math.sqrt(1 / n_control + 1 / n_treatment)


def experiment_duration(
    n_per_variant: int, variants: int, daily_users: int, allocation: float = 1.0
) -> tuple[int, int]:
    """Return (minimum days, recommended days rounded up to whole weeks, at least 7)."""
    if daily_users <= 0 or not 0 < allocation <= 1:
        raise ValueError("daily_users must be > 0 and allocation in (0, 1]")
    min_days = math.ceil(n_per_variant * variants / (daily_users * allocation))
    return min_days, max(7, math.ceil(min_days / 7) * 7)

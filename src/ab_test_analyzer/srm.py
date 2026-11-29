"""Sample ratio mismatch check with a pure-Python chi-square survival function."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


def _gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x)."""
    if x <= 0:
        return 1.0
    log_prefix = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        while abs(term) > abs(total) * 1e-16:
            n += 1
            term *= x / n
            total += term
        return max(0.0, min(1.0, 1.0 - total * math.exp(log_prefix)))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(log_prefix) * h))


def chi2_survival(x: float, df: int) -> float:
    """Return P(chi-square with df degrees of freedom >= x)."""
    return _gamma_q(df / 2.0, x / 2.0)


@dataclass(frozen=True)
class SrmResult:
    """Result of a sample ratio check."""

    observed: dict[str, int]
    expected: dict[str, float]
    chi2: float
    df: int
    p_value: float
    alpha: float

    @property
    def passed(self) -> bool:
        """True when no mismatch is detected."""
        return self.p_value >= self.alpha


def srm_test(
    observed: Mapping[str, int],
    split: Mapping[str, float] | None = None,
    alpha: float = 0.001,
) -> SrmResult:
    """Chi-square goodness-of-fit test of observed counts against the planned split.

    Args:
        observed: Users per variant.
        split: Expected share per variant; equal split when None.
        alpha: The check fails when the p-value is below this value.

    Returns:
        The SRM result.

    Raises:
        ValueError: If the split is invalid or an expected count is zero.
    """
    labels = sorted(observed)
    if len(labels) < 2:
        raise ValueError("SRM needs at least 2 variants")
    shares = dict(split) if split is not None else {v: 1 / len(labels) for v in labels}
    if set(shares) != set(labels):
        raise ValueError("split must cover exactly the observed variants")
    if abs(sum(shares.values()) - 1) > 1e-9:
        raise ValueError("split shares must sum to 1")
    total = sum(observed.values())
    expected = {v: total * shares[v] for v in labels}
    if any(e == 0 for e in expected.values()):
        raise ValueError("expected count of 0 for a variant; cannot run SRM")
    chi2 = sum((observed[v] - expected[v]) ** 2 / expected[v] for v in labels)
    df = len(labels) - 1
    return SrmResult(dict(observed), expected, chi2, df, chi2_survival(chi2, df), alpha)

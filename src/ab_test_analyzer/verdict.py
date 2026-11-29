"""Decision rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DISCLAIMER = "A verdict is statistical evidence, not a business decision."


@dataclass(frozen=True)
class GuardrailInput:
    """Adjusted result of one guardrail for one treatment."""

    name: str
    p_adjusted: float | None
    diff: float
    harmful: str


@dataclass(frozen=True)
class Verdict:
    """A verdict label with a human-readable reason."""

    label: str
    reason: str


def decide(
    srm_passed: bool,
    p_adjusted: float | None,
    diff: float,
    ci: tuple[float, float] | None,
    control_mean: float,
    alpha: float,
    mde: float | None,
    guardrails: Sequence[GuardrailInput] = (),
) -> Verdict:
    """Return WIN, LOSS, BLOCKED, FLAT, INCONCLUSIVE or INVALID for one treatment."""
    if not srm_passed:
        return Verdict("INVALID", "sample ratio mismatch")
    significant = p_adjusted is not None and p_adjusted < alpha
    if significant and diff < 0:
        return Verdict("LOSS", "primary metric significantly decreased")
    if significant and diff > 0:
        harmed = [
            g.name
            for g in guardrails
            if g.p_adjusted is not None
            and g.p_adjusted < alpha
            and (g.diff > 0 if g.harmful == "up" else g.diff < 0)
        ]
        if harmed:
            return Verdict("BLOCKED", "guardrail significantly harmed: " + ", ".join(harmed))
        return Verdict("WIN", "primary metric significantly increased")
    if mde is not None and ci is not None and control_mean != 0:
        limit = mde * abs(control_mean)
        if limit > 0 and -limit < ci[0] and ci[1] < limit:
            return Verdict("FLAT", "confidence interval lies inside the +/- mde band")
    return Verdict("INCONCLUSIVE", "no significant effect and no proof of equivalence")

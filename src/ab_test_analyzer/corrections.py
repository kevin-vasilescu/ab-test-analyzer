"""Multiple-comparison corrections. None p-values are excluded and stay None."""

from __future__ import annotations

from collections.abc import Sequence


def _present(pvals: Sequence[float | None]) -> list[tuple[int, float]]:
    return [(i, p) for i, p in enumerate(pvals) if p is not None]


def bonferroni(pvals: Sequence[float | None]) -> list[float | None]:
    """Bonferroni adjustment: min(1, m * p)."""
    m = len(_present(pvals))
    return [None if p is None else min(1.0, m * p) for p in pvals]


def holm(pvals: Sequence[float | None]) -> list[float | None]:
    """Holm step-down adjustment, returned in the original order."""
    items = sorted(_present(pvals), key=lambda t: t[1])
    m = len(items)
    out: list[float | None] = [None] * len(pvals)
    running = 0.0
    for rank, (idx, p) in enumerate(items):
        running = max(running, (m - rank) * p)
        out[idx] = min(1.0, running)
    return out


def benjamini_hochberg(pvals: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjustment, returned in the original order."""
    items = sorted(_present(pvals), key=lambda t: t[1])
    m = len(items)
    out: list[float | None] = [None] * len(pvals)
    running = 1.0
    for rank in range(m, 0, -1):
        idx, p = items[rank - 1]
        running = min(running, m * p / rank)
        out[idx] = min(1.0, running)
    return out


def adjust(pvals: Sequence[float | None], method: str) -> list[float | None]:
    """Apply a named correction: holm, bonferroni, bh or none."""
    if method == "holm":
        return holm(pvals)
    if method == "bonferroni":
        return bonferroni(pvals)
    if method == "bh":
        return benjamini_hochberg(pvals)
    if method == "none":
        return list(pvals)
    raise ValueError("correction must be one of: holm, bonferroni, bh, none")

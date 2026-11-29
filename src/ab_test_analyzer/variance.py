"""CUPED variance reduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CupedResult:
    """Adjusted values and diagnostics."""

    adjusted: FloatArray
    theta: float
    variance_reduction: float
    correlation: float
    applied: bool


def cuped_adjust(y: FloatArray, x: FloatArray) -> CupedResult:
    """Adjust y with the pre-experiment covariate x: y - theta * (x - mean(x)).

    Args:
        y: Metric values (both arms pooled).
        x: Covariate values in the same order.

    Returns:
        The adjustment. When var(x) is 0 the values are returned unchanged
        with applied=False.
    """
    var_x = float(np.var(x, ddof=1)) if len(x) > 1 else 0.0
    var_y = float(np.var(y, ddof=1)) if len(y) > 1 else 0.0
    if var_x == 0.0:
        return CupedResult(y.copy(), 0.0, 0.0, 0.0, False)
    theta = float(np.cov(x, y, ddof=1)[0, 1] / var_x)
    adjusted = y - theta * (x - x.mean())
    reduction = 1 - float(np.var(adjusted, ddof=1)) / var_y if var_y > 0 else 0.0
    corr = float(np.corrcoef(x, y)[0, 1]) if var_y > 0 else 0.0
    return CupedResult(adjusted, theta, reduction, corr, True)

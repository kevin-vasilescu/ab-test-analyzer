"""Deterministic synthetic experiment generator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_sample(
    users: int = 40000,
    days: int = 21,
    seed: int = 42,
    variants: int = 2,
    effect: float = 0.12,
    srm: bool = False,
) -> pd.DataFrame:
    """Create a synthetic experiment with fake user ids.

    Args:
        users: Number of users.
        days: Length of the experiment in days.
        seed: Random seed.
        variants: Number of variants including control.
        effect: Relative conversion lift for treatments.
        srm: Inject a deliberate allocation imbalance.

    Returns:
        A frame with columns user_id, variant, timestamp, segment, converted,
        revenue, unsubscribed and pre_revenue.
    """
    rng = np.random.default_rng(seed)
    names = ["control"] + ["treatment" if variants == 2 else f"treatment_{chr(97 + i)}"
                           for i in range(variants - 1)]
    weights = np.full(variants, 1.0 / variants)
    if srm:
        weights = np.array([0.5] + [0.5 / (variants - 1)] * (variants - 1))
        weights[0] -= 0.06
        weights[1:] += 0.06 / (variants - 1)
    arm = rng.choice(variants, size=users, p=weights)
    activity = rng.lognormal(0.0, 0.8, users)
    weight = activity**1.5
    base = np.minimum(0.08 * weight / weight.mean(), 0.95)
    lift = np.where(arm > 0, 1 + effect, 1.0)
    converted = (rng.random(users) < np.minimum(base * lift, 1.0)).astype(int)
    revenue = np.where(converted == 1, 20 * activity * rng.lognormal(0, 0.3, users), 0.0)
    pre_revenue = 20 * activity * rng.lognormal(0, 0.3, users)
    start = pd.Timestamp("2026-01-05")
    stamps = start + pd.to_timedelta(rng.integers(0, days, users), unit="D") + pd.to_timedelta(
        rng.integers(0, 86400, users), unit="s")
    return pd.DataFrame({
        "user_id": [f"u{i:06d}" for i in range(1, users + 1)],
        "variant": [names[a] for a in arm],
        "timestamp": stamps.strftime("%Y-%m-%d %H:%M:%S"),
        "segment": rng.choice(["mobile", "desktop", "tablet"], size=users, p=[0.55, 0.35, 0.10]),
        "converted": converted,
        "revenue": np.round(revenue, 2),
        "unsubscribed": (rng.random(users) < 0.01).astype(int),
        "pre_revenue": np.round(pre_revenue, 2),
    })

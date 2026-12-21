"""Confidence intervals used by every experiment."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import t as student_t


def mean_ci_95(values: list[float]) -> dict[str, float]:
    """Mean with a 95% confidence interval (Student t, correct for samples of about 30)."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "margin": None}
    mean = float(np.mean(values))
    margin = 0.0
    if n > 1:
        margin = float(student_t.ppf(0.975, n - 1) * np.std(values, ddof=1) / math.sqrt(n))
    return {
        "n": n,
        "mean": round(mean, 3),
        "ci_low": round(mean - margin, 3),
        "ci_high": round(mean + margin, 3),
        "margin": round(margin, 3),
    }


def wilson_ci_95(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (safe for rates near 0 or 1)."""
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))

"""Confidence intervals and reproducible sampling by float."""

import hashlib

import numpy as np


def _mantel_haenszel_from_strata(a, b, c, d, weights=1.0) -> float:
    """Pool 2×2 tables. Cluster resampling repeats whole strata via weights."""
    n = a + b + c + d
    with np.errstate(invalid='ignore', divide='ignore'):
        numerator = np.where(n > 0, weights * a * d / n, 0.0).sum()
        denominator = np.where(n > 0, weights * b * c / n, 0.0).sum()
    if denominator == 0:
        return np.inf if numerator > 0 else np.nan
    return float(numerator / denominator)


def _binomial_wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    from scipy.stats import binomtest
    interval = binomtest(int(successes), int(total)).proportion_ci(0.95, method='wilson')
    return float(interval.low), float(interval.high)


def _stable_analysis_seed(base_seed: int, *parts: object) -> int:
    """Derive the same resampling seed for a given comparison."""
    payload = '|'.join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return int(digest[:8], 16)


def _platform_bootstrap(platforms, statistic, draws: int, seed: int) -> np.ndarray:
    """Resample floats together with all their profiles."""
    platforms = np.asarray(platforms)
    members = [np.flatnonzero(platforms == platform) for platform in np.unique(platforms)]
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=float)
    for draw in range(draws):
        selected = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in selected])
        values[draw] = statistic(rows)
    return values[np.isfinite(values)]

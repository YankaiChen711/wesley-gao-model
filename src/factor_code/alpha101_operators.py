"""Modern pandas operators for the verified WorldQuant Alpha101 subset.

All Series use a sorted MultiIndex named (code, date).  Windows are trading
observations and positive non-integer windows are floored, as specified in the
paper.  No operator uses future observations.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _window(value: float) -> int:
    result = int(math.floor(float(value)))
    if result < 1:
        raise ValueError(f"window must be positive, got {value}")
    return result


def _clean(series: pd.Series) -> pd.Series:
    return series.replace([np.inf, -np.inf], np.nan).sort_index()


def cs_rank(series: pd.Series) -> pd.Series:
    """Normalized cross-sectional percentile rank on each date."""
    return _clean(series).groupby(level="date", sort=False).rank(
        method="average", pct=True, na_option="keep"
    )


def delay(series: pd.Series, days: float) -> pd.Series:
    return series.groupby(level="code", sort=False).shift(_window(days))


def delta(series: pd.Series, days: float) -> pd.Series:
    return series.groupby(level="code", sort=False).diff(_window(days))


def ts_sum(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).sum().droplevel(0)


def ts_min(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).min().droplevel(0)


def ts_max(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).max().droplevel(0)


def ts_std(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).std(ddof=1).droplevel(0)


def ts_rank(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).rank(
        method="average", pct=True
    ).droplevel(0)


def ts_argmax(series: pd.Series, days: float) -> pd.Series:
    """One-based position of the maximum from oldest (1) to newest (window)."""
    n = _window(days)
    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).apply(
        lambda values: float(np.argmax(values) + 1), raw=True
    ).droplevel(0)


def _rolling_pair(x: pd.Series, y: pd.Series, days: float, kind: str) -> pd.Series:
    n = _window(days)
    pair = pd.concat({"x": x, "y": y}, axis=1)

    def calculate(group: pd.DataFrame) -> pd.Series:
        left = group["x"].droplevel("code")
        right = group["y"].droplevel("code")
        if kind == "corr":
            value = left.rolling(n, min_periods=n).corr(right)
        else:
            value = left.rolling(n, min_periods=n).cov(right, ddof=1)
        code = group.index.get_level_values("code")[0]
        value.index = pd.MultiIndex.from_arrays(
            [[code] * len(value), value.index], names=["code", "date"]
        )
        return value

    pieces = [calculate(group) for _, group in pair.groupby(level="code", sort=False)]
    return _clean(pd.concat(pieces)).reindex(pair.index)


def correlation(x: pd.Series, y: pd.Series, days: float) -> pd.Series:
    return _rolling_pair(x, y, days, "corr")


def covariance(x: pd.Series, y: pd.Series, days: float) -> pd.Series:
    return _rolling_pair(x, y, days, "cov")


def decay_linear(series: pd.Series, days: float) -> pd.Series:
    n = _window(days)
    weights = np.arange(1.0, n + 1.0)
    denominator = weights.sum()

    def weighted(values: np.ndarray) -> float:
        return float(np.dot(values, weights) / denominator)

    return series.groupby(level="code", sort=False).rolling(n, min_periods=n).apply(
        weighted, raw=True
    ).droplevel(0)


def signed_power(base: pd.Series, exponent: float | pd.Series) -> pd.Series:
    """Preserve the sign of the base, including for fractional exponents."""
    return np.sign(base) * np.power(np.abs(base), exponent)


def scale(series: pd.Series, target: float = 1.0) -> pd.Series:
    clean = _clean(series)
    denominator = clean.abs().groupby(level="date", sort=False).transform("sum")
    return safe_divide(clean * target, denominator)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.where(denominator != 0)
    return _clean(result)

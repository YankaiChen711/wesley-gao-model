"""Paper-checked Alpha101 factors used by this project.

Prices are back-adjusted fields supplied by the replacement dataset.  For
Alpha017 and Alpha039, ``adv20`` follows the teacher repository's internally
consistent share-volume convention (20-day mean volume).  The paper describes
ADV as dollar volume; that alternative is evaluated as a robustness variant,
not silently mixed into the main definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha101_operators import (
    correlation,
    covariance,
    cs_rank,
    decay_linear,
    delay,
    delta,
    scale,
    safe_divide,
    ts_argmax,
    ts_max,
    ts_min,
    ts_rank,
    ts_sum,
)


def _inputs(data: pd.DataFrame):
    return (
        data["adj_open"], data["adj_high"], data["adj_low"],
        data["adj_close"], data["adj_vwap"], data["volume"], data["returns"]
    )


def alpha002(data: pd.DataFrame) -> pd.Series:
    open_, _, _, close, _, volume, _ = _inputs(data)
    log_volume = np.log(volume.where(volume > 0))
    return -correlation(cs_rank(delta(log_volume, 2)), cs_rank((close - open_) / open_), 6)


def alpha003(data: pd.DataFrame) -> pd.Series:
    open_, _, _, _, _, volume, _ = _inputs(data)
    return -correlation(cs_rank(open_), cs_rank(volume), 10)


def alpha004(data: pd.DataFrame) -> pd.Series:
    _, _, low, _, _, _, _ = _inputs(data)
    return -ts_rank(cs_rank(low), 9)


def alpha006(data: pd.DataFrame) -> pd.Series:
    open_, _, _, _, _, volume, _ = _inputs(data)
    return -correlation(open_, volume, 10)


def alpha007(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, volume, _ = _inputs(data)
    change = delta(close, 7)
    active = volume > (ts_sum(volume, 20) / 20.0)
    signal = -ts_rank(change.abs(), 60) * np.sign(change)
    return signal.where(active, -1.0)


def alpha008(data: pd.DataFrame) -> pd.Series:
    """Correct formula: -rank(temp - delay(temp, 10)) == -rank(temp.diff(10))."""
    open_, _, _, _, _, _, returns = _inputs(data)
    temp = ts_sum(open_, 5) * ts_sum(returns, 5)
    return -cs_rank(temp - delay(temp, 10))


def _alpha009_base(close: pd.Series, window: int) -> pd.Series:
    change = delta(close, 1)
    all_positive = ts_min(change, window) > 0
    all_negative = ts_max(change, window) < 0
    return change.where(all_positive | all_negative, -change)


def alpha009(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, _, _ = _inputs(data)
    return _alpha009_base(close, 5)


def alpha010(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, _, _ = _inputs(data)
    return cs_rank(_alpha009_base(close, 4))


def alpha011(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, vwap, volume, _ = _inputs(data)
    gap = vwap - close
    return (cs_rank(ts_max(gap, 3)) + cs_rank(ts_min(gap, 3))) * cs_rank(delta(volume, 3))


def alpha012(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, volume, _ = _inputs(data)
    return np.sign(delta(volume, 1)) * -delta(close, 1)


def alpha014(data: pd.DataFrame) -> pd.Series:
    open_, _, _, _, _, volume, returns = _inputs(data)
    return -cs_rank(delta(returns, 3)) * correlation(open_, volume, 10)


def alpha016(data: pd.DataFrame) -> pd.Series:
    _, high, _, _, _, volume, _ = _inputs(data)
    return -cs_rank(covariance(cs_rank(high), cs_rank(volume), 5))


def alpha017(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, volume, _ = _inputs(data)
    adv20 = ts_sum(volume, 20) / 20.0
    return (
        -cs_rank(ts_rank(close, 10))
        * cs_rank(delta(delta(close, 1), 1))
        * cs_rank(ts_rank(safe_divide(volume, adv20), 5))
    )


def alpha020(data: pd.DataFrame) -> pd.Series:
    open_, high, low, close, _, _, _ = _inputs(data)
    return (
        -cs_rank(open_ - delay(high, 1))
        * cs_rank(open_ - delay(close, 1))
        * cs_rank(open_ - delay(low, 1))
    )


def alpha024(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, _, _ = _inputs(data)
    trend = safe_divide(delta(ts_sum(close, 100) / 100.0, 100), delay(close, 100))
    return (-delta(close, 3)).where(trend > 0.05, -(close - ts_min(close, 100)))


def alpha025(data: pd.DataFrame) -> pd.Series:
    _, high, _, close, vwap, volume, returns = _inputs(data)
    adv20 = ts_sum(volume, 20) / 20.0
    return cs_rank((-returns) * adv20 * vwap * (high - close))


def alpha033(data: pd.DataFrame) -> pd.Series:
    open_, _, _, close, _, _, _ = _inputs(data)
    return cs_rank(open_ / close - 1.0)


def alpha038(data: pd.DataFrame) -> pd.Series:
    open_, _, _, close, _, _, _ = _inputs(data)
    return -cs_rank(ts_rank(close, 10)) * cs_rank(safe_divide(close, open_))


def alpha039(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, volume, returns = _inputs(data)
    adv20 = ts_sum(volume, 20) / 20.0
    liquidity = decay_linear(safe_divide(volume, adv20), 9)
    return (
        -cs_rank(delta(close, 7) * (1.0 - cs_rank(liquidity)))
        * (1.0 + cs_rank(ts_sum(returns, 250)))
    )


def alpha041(data: pd.DataFrame) -> pd.Series:
    _, high, low, _, vwap, _, _ = _inputs(data)
    return np.sqrt(high * low) - vwap


def alpha040(data: pd.DataFrame) -> pd.Series:
    _, high, _, _, _, volume, _ = _inputs(data)
    from alpha101_operators import ts_std
    return -cs_rank(ts_std(high, 10)) * correlation(high, volume, 10)


def alpha043(data: pd.DataFrame) -> pd.Series:
    _, _, _, close, _, volume, _ = _inputs(data)
    adv20 = ts_sum(volume, 20) / 20.0
    return ts_rank(safe_divide(volume, adv20), 20) * ts_rank(-delta(close, 7), 8)


def alpha044(data: pd.DataFrame) -> pd.Series:
    _, high, _, _, _, volume, _ = _inputs(data)
    return -correlation(high, cs_rank(volume), 5)


def alpha052(data: pd.DataFrame) -> pd.Series:
    _, _, low, _, _, volume, returns = _inputs(data)
    recent_low = ts_min(low, 5)
    return (
        (-recent_low + delay(recent_low, 5))
        * cs_rank((ts_sum(returns, 240) - ts_sum(returns, 20)) / 220.0)
        * ts_rank(volume, 5)
    )


def alpha055(data: pd.DataFrame) -> pd.Series:
    _, high, low, close, _, volume, _ = _inputs(data)
    low12 = ts_min(low, 12)
    position = safe_divide(close - low12, ts_max(high, 12) - low12)
    return -correlation(cs_rank(position), cs_rank(volume), 6)


def alpha060(data: pd.DataFrame) -> pd.Series:
    _, high, low, close, _, volume, _ = _inputs(data)
    location = safe_divide((close - low) - (high - close), high - low) * volume
    return -(2.0 * scale(cs_rank(location)) - scale(cs_rank(ts_argmax(close, 10))))


def alpha101(data: pd.DataFrame) -> pd.Series:
    open_, high, low, close, _, _, _ = _inputs(data)
    return safe_divide(close - open_, high - low + 0.001)


SELECTED = {
    2: alpha002,
    12: alpha012,
    16: alpha016,
    17: alpha017,
    20: alpha020,
    33: alpha033,
    39: alpha039,
    52: alpha052,
    55: alpha055,
    101: alpha101,
}


AUDIT_EXAMPLES = {8: alpha008, 41: alpha041}


CANDIDATES = {
    2: alpha002, 3: alpha003, 4: alpha004, 6: alpha006, 7: alpha007,
    8: alpha008, 9: alpha009, 10: alpha010, 11: alpha011, 12: alpha012,
    14: alpha014, 16: alpha016, 17: alpha017, 20: alpha020, 24: alpha024,
    25: alpha025, 33: alpha033, 38: alpha038, 39: alpha039, 40: alpha040,
    41: alpha041, 43: alpha043, 44: alpha044, 52: alpha052, 55: alpha055,
    60: alpha060, 101: alpha101,
}

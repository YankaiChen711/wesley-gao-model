"""Alpha101 subset for the group-confirmed main-board study."""

from alpha101_operators import cs_rank, delay, delta, safe_divide, signed_power, ts_argmax, ts_min, ts_std, ts_sum
from verified_factors import CANDIDATES as LEGACY_CANDIDATES


def alpha001(data):
    """Day position is 1=oldest, 5=newest, with earliest occurrence on ties."""
    returns = data['returns']
    branch = data['adj_close'].where(returns.ge(0), ts_std(returns, 20)).where(returns.notna())
    return cs_rank(ts_argmax(signed_power(branch, 2), 5)) - 0.5


def alpha024(data):
    close = data['adj_close']
    trend = safe_divide(delta(ts_sum(close, 100) / 100, 100), delay(close, 100))
    reversal = -(close - ts_min(close, 100))
    return reversal.where(trend.le(0.05), -delta(close, 3)).where(trend.notna())


# Covers the prior ten candidates and additional formulas without cap,
# industry neutralization or the share-volume versus dollar-volume ADV issue.
CANDIDATES = {
    key: LEGACY_CANDIDATES[key]
    for key in (2, 3, 4, 6, 8, 11, 12, 14, 16, 20, 33, 38, 40, 41, 44, 55, 101)
}
CANDIDATES.update({1: alpha001, 24: alpha024})
CANDIDATES = dict(sorted(CANDIDATES.items()))

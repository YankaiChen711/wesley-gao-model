"""Peer-defined candidate signals used by the Top2 factor build."""

import numpy as np

from alpha101_operators import correlation, covariance, delay, safe_divide, ts_max, ts_std, ts_sum


def mean(series, n):
    return ts_sum(series, n) / n


def build_peer(d, market_returns):
    good = d.suspended.eq(0) & d.volume.gt(0)
    returns = d.returns.where(good & d.adj_inconsistent.eq(0))
    close = d.adj_close.where(good & d.adj_close.gt(0))
    high = d.adj_high.where(good & d.adj_high.gt(0))
    amount = d.amount.where(good & d.amount_stale.eq(0) & d.amount.gt(0))
    change = close - delay(close, 1)

    yield 'MOM_REV20', 1 - np.exp(ts_sum(np.log1p(returns), 20))
    yield 'MOM_60', np.expm1(ts_sum(np.log1p(returns), 60))
    yield 'MOM_12_1', safe_divide(delay(close, 21), delay(close, 252)) - 1
    yield 'MOM_52WH', safe_divide(close, ts_max(high, 252))
    yield 'VOL_STD60', -ts_std(returns, 60)
    rho = correlation(returns, market_returns, 60).clip(-1, 1)
    yield 'VOL_IVOL', -ts_std(returns, 60) * np.sqrt(1 - rho.pow(2))
    yield 'VOL_BETA', -safe_divide(covariance(returns, market_returns, 60), ts_std(market_returns, 60).pow(2))
    downside = returns.where(returns.lt(0), 0).where(returns.notna())
    count = ts_sum(returns.lt(0).astype(float).where(returns.notna()), 60)
    squares = ts_sum(downside.pow(2), 60)
    variance = safe_divide(squares - safe_divide(ts_sum(downside, 60).pow(2), count), count - 1)
    yield 'VOL_DOWN', -np.sqrt(variance.clip(lower=0)).where(count.ge(5))
    yield 'LIQ_TURN', -np.log(safe_divide(amount, d.circ_mv.where(d.circ_mv.gt(0)) * 10000))
    yield 'LIQ_AMIHUD', mean(safe_divide(returns.abs(), amount), 20)
    average_amount = mean(amount, 20)
    yield 'LIQ_AMT20', 1 - safe_divide(average_amount, delay(average_amount, 20))
    yield 'TEC_BIAS20', 1 - safe_divide(close, mean(close, 20))
    gains = ts_sum(change.clip(lower=0), 14)
    losses = ts_sum(-change.clip(upper=0), 14)
    yield 'TEC_RSI14', -100 * safe_divide(gains, gains + losses)

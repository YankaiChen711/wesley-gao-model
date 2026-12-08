import numpy as np


def eligible_rows(panel):
    return (panel.pool_ok.eq(1) & np.isfinite(panel.pb) & panel.pb.gt(0)
            & np.isfinite(panel.market_cap) & panel.market_cap.gt(0))


def rank_candidates(panel, signal_to_trade, scores):
    """Rank each month using only the signal-day universe and characteristics."""
    sample = panel.loc[panel.date.isin(signal_to_trade.index)].copy()
    sample['trade_date'] = sample.date.map(signal_to_trade)
    ranked = sample.loc[eligible_rows(sample)].copy()
    ranked['pool_size'] = sample.groupby('date').pool_ok.sum().reindex(ranked.date).to_numpy()
    ranked['eligible_count'] = ranked.groupby('date').code.transform('size')
    ranked['pb_rank'] = ranked.groupby('date').pb.rank(ascending=False, method='average')
    ranked['market_cap_rank'] = ranked.groupby('date').market_cap.rank(ascending=False, method='average')
    ranked = ranked.merge(scores, on=['date', 'code'], how='left', validate='one_to_one')
    if not np.isfinite(ranked.score).all():
        raise ValueError('Rolling scores must cover the eligible stocks for every signal date.')
    ranked = ranked.sort_values(['date', 'score', 'code'], ascending=[True, False, True])
    ranked['rank'] = ranked.groupby('date').cumcount() + 1
    return ranked


def execution_candidates(ranked, count, signal_to_trade):
    """Load enough quotes even when none of the blocked names are already held."""
    buy_flags = ranked.loc[ranked.ok_tradable_next.eq(1)]
    cutoff = buy_flags.groupby('date').nth(count - 1).set_index('date')['rank']
    if cutoff.reindex(signal_to_trade.index).isna().any():
        raise ValueError('At least one rebalance lacks enough buyable stocks to complete the target.')
    return ranked.loc[ranked['rank'].le(ranked.date.map(cutoff))].copy()

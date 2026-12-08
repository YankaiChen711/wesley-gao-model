from pathlib import Path

import numpy as np
import pandas as pd


def load_inputs(root, config):
    data = root / config['data_dir']
    panel = pd.read_csv(data / 'sh/monthly.csv', parse_dates=['date', 'next_open_date', 'pb_date'])
    calendar = pd.DatetimeIndex(pd.read_csv(data / '源表/trade_calendar_full.csv', parse_dates=['date']).date)
    csi = pd.read_csv(data / '源表/csi300_daily.csv', parse_dates=['date']).set_index('date')
    events = pd.read_csv(data / '事件清单.csv', parse_dates=['last_date'])
    events = events.loc[events['市场'].eq('SH')].set_index('code')
    if panel.duplicated(['date', 'code']).any() or not csi.index.is_unique or not calendar.is_unique:
        raise ValueError('Duplicate input keys.')
    if not calendar.is_monotonic_increasing or not csi.code.eq('sh.000300').all():
        raise ValueError('Calendar or CSI 300 identity is invalid.')
    expected_pool = (panel.is_main_board.eq(1) & panel.listed_trading_days.ge(252)
                     & panel.is_st.eq(0) & panel.suspended.eq(0) & panel.volume_me.gt(0)
                     & panel.amount_20d_n.eq(20) & panel.amount_20d.ge(10_000_000))
    if not expected_pool.eq(panel.pool_ok.eq(1)).all():
        raise ValueError('pool_ok disagrees with the agreed universe.')
    if not panel.pb_valid.eq(panel.pb.gt(0)).all():
        raise ValueError('pb_valid disagrees with PB.')
    if not panel.loc[panel.pb.notna(), 'date'].eq(panel.loc[panel.pb.notna(), 'pb_date']).all():
        raise ValueError('PB observation is not from its signal date.')
    quote_days = calendar[(calendar >= panel.date.min().replace(day=1)) & (calendar <= panel.date.max())]
    monthly_ends = pd.Series(quote_days, index=quote_days).groupby(quote_days.to_period('M')).max()
    if not pd.DatetimeIndex(monthly_ends).equals(pd.DatetimeIndex(sorted(panel.date.unique()))):
        raise ValueError('Panel month ends disagree with trading calendar.')
    panel = panel.drop(columns=['circ_mv', 'next_ret', 'benchmark_ret', 'benchmark_ret_hs300'])
    signal_dates = pd.DatetimeIndex(monthly_ends)
    signal_dates = signal_dates[signal_dates < calendar[-1]]
    trade_dates = calendar[calendar.searchsorted(signal_dates, side='right')]
    signal_to_trade = pd.Series(trade_dates, index=signal_dates, name='trade_date')
    signal_to_trade = signal_to_trade.loc[signal_to_trade.between(config['start'], config['end'])]
    trading_days = calendar[(calendar >= config['start']) & (calendar <= config['end'])]
    quote = csi.reindex(trading_days)[['open', 'close']]
    if not np.isfinite(quote).to_numpy().all() or quote.le(0).any().any():
        raise ValueError('CSI 300 has missing or invalid prices on the strategy calendar.')
    return data, panel, signal_to_trade, trading_days, quote, events


def load_daily(data: Path, codes):
    daily = pd.read_pickle(data / 'sh/daily.pkl')
    cols = ['open', 'close', 'adj_open', 'adj_close', 'backAdjustFactor', 'suspended',
            'volume', 'preclose', 'is_st', 'list_date', 'amount', 'amount_stale']
    daily = daily.loc[daily.index.get_level_values('code').isin(codes), cols].sort_index()
    if not daily.index.is_unique:
        raise ValueError('Duplicate daily (code, date) keys.')
    return daily

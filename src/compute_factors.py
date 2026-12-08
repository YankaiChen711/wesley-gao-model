"""Compute the 11 candidate factors on the v12 Shanghai main-board pool.

Adapted from 多因子滚动验证/src/compute_factors.py, pointing at the local v12 package.
Outputs: output/factors/factor_matrix_z.csv, pool_meta.csv
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from repro_paths import DATA, WORK

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'factor_code'))

from compare_peer_factors import build_peer  # noqa: E402
from screen_protocol import factor_inputs, preprocess  # noqa: E402
from verified_factors import (  # noqa: E402
    alpha003, alpha006, alpha016, alpha040, alpha044, alpha055,
)

OUT = WORK / 'factors'
MAIN_PREFIXES = ('600', '601', '603', '605')
ALPHAS = {'Alpha003': alpha003, 'Alpha006': alpha006, 'Alpha016': alpha016,
          'Alpha040': alpha040, 'Alpha044': alpha044, 'Alpha055': alpha055}
PEERS = ['MOM_REV20', 'VOL_STD60', 'VOL_IVOL', 'LIQ_TURN', 'LIQ_AMT20']
PEER_FIELDS = ['adj_open', 'adj_high', 'adj_low', 'adj_close', 'adj_vwap', 'volume',
               'returns', 'suspended', 'adj_inconsistent', 'amount', 'amount_stale', 'circ_mv']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(
        DATA / 'sh/monthly.csv', low_memory=False,
        usecols=['date', 'code', 'pool_ok', 'pb', 'market_cap', 'mv_inconsistent',
                 'next_open_date', 'next_open_px'],
        parse_dates=['date', 'next_open_date'])
    eligible = (monthly.pool_ok.eq(1) & monthly.code.str.startswith(MAIN_PREFIXES)
                & np.isfinite(monthly.pb) & monthly.pb.gt(0)
                & np.isfinite(monthly.market_cap) & monthly.market_cap.gt(0))
    pool = monthly.loc[eligible, ['date', 'code', 'pb', 'market_cap', 'mv_inconsistent']].copy()
    pool = pool.set_index(['code', 'date']).sort_index()
    assert pool.index.is_unique
    print(f'pool rows: {len(pool)}', flush=True)

    opens = monthly.set_index(['code', 'date'])[['next_open_date', 'next_open_px']].sort_index()
    entry = opens.reindex(pool.index)
    dates = pd.DatetimeIndex(sorted(monthly.date.unique()))
    nxt = pd.Series(dates[1:], index=dates[:-1])
    exit_keys = pd.MultiIndex.from_arrays(
        [pool.index.get_level_values('code'), pool.index.get_level_values('date').map(nxt)],
        names=['code', 'date'])
    exitq = opens.reindex(exit_keys)
    label = exitq.next_open_px.to_numpy() / entry.next_open_px.to_numpy() - 1
    usable = (np.isfinite(label) & entry.next_open_px.gt(0).to_numpy()
              & exitq.next_open_px.gt(0).to_numpy()
              & entry.next_open_date.gt(pool.index.get_level_values('date')).to_numpy()
              & exitq.next_open_date.gt(entry.next_open_date.to_numpy()).to_numpy())
    labels = pd.Series(np.where(usable, label, np.nan), index=pool.index, name='ret_o2o')
    meta = pool.copy()
    meta['entry_open_date'] = entry.next_open_date.to_numpy()
    meta['exit_open_date'] = exitq.next_open_date.to_numpy()
    meta['ret_o2o'] = labels
    meta.reset_index().to_csv(OUT / 'pool_meta.csv', index=False, encoding='utf-8-sig')
    print(f'labels usable: {int(labels.notna().sum())}', flush=True)

    daily = pd.read_pickle(DATA / 'sh/daily.pkl')
    dates_d = daily.index.get_level_values('date')
    codes_d = daily.index.get_level_values('code')
    data = daily.loc[codes_d.str.startswith(MAIN_PREFIXES), PEER_FIELDS].sort_index().copy()
    del daily, dates_d, codes_d
    gc.collect()
    calendar = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(DATA / '源表/trade_calendar_full.csv').iloc[:, 0])).sort_values()
    last_signal = pool.index.get_level_values('date').max()
    cleaned = factor_inputs(data[['adj_open', 'adj_high', 'adj_low', 'adj_close', 'adj_vwap',
                                  'volume', 'returns', 'suspended', 'amount_stale',
                                  'adj_inconsistent']], calendar, last_signal)

    raw = pd.DataFrame(index=pool.index)
    for name, func in ALPHAS.items():
        raw[name] = func(cleaned).reindex(pool.index).replace([np.inf, -np.inf], np.nan)
        print(name, 'done', flush=True)
    del cleaned
    gc.collect()

    peer_input = data[['adj_close', 'adj_high', 'volume', 'returns', 'suspended',
                       'adj_inconsistent', 'amount', 'amount_stale', 'circ_mv']].copy()
    market = pd.read_csv(DATA / '源表/csi300_daily.csv', usecols=['date', 'close'],
                         parse_dates=['date']).set_index('date').sort_index().close.pct_change(fill_method=None)
    market_returns = pd.Series(market.reindex(peer_input.index.get_level_values('date')).to_numpy(),
                               index=peer_input.index)
    for name, values in build_peer(peer_input, market_returns):
        if name in PEERS:
            raw[name] = values.reindex(pool.index).replace([np.inf, -np.inf], np.nan)
            print(name, 'done', flush=True)
    del data, peer_input
    gc.collect()

    raw['LIQ_TURN'] = raw['LIQ_TURN'].where(pool.mv_inconsistent.eq(0))
    raw['VAL_BP'] = 1 / pool.pb
    raw['SIZE_MV'] = -np.log(pool.market_cap)

    z = raw.groupby(level='date').transform(preprocess, mad_multiplier=3)
    z.insert(0, 'code', z.index.get_level_values('code'))
    z.insert(1, 'date', z.index.get_level_values('date'))
    z.to_csv(OUT / 'factor_matrix_z.csv', index=False, encoding='utf-8-sig', float_format='%.10g')
    print('saved', OUT / 'factor_matrix_z.csv', flush=True)
    print(raw.notna().mean().round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()

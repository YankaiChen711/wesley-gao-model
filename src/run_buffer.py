"""Top2 + BP/Size, 40 holdings, with a turnover buffer.

Buffer rule: a held name is kept as long as it still ranks inside hold*buffer;
a new name must rank inside hold to be admitted. Backups are appended so the
engine can replace blocked buys without shrinking the portfolio.
"""
import json

import numpy as np
import pandas as pd

from repro_paths import CONFIG, DATA, WORK

from run_new import (BASE, CANDIDATES, FAC, YEARS, risk_metrics,
                     window_scores, yearly_returns)
from engine.backtest import run as engine_run
from engine.baseline import rank_candidates
from engine.data_io import load_daily, load_inputs

OUT = WORK / 'out_buffer'


def build_scores(frame):
    """Top2 by 3-year score, equal weight with BP and size."""
    vmap = frame.date.dt.year + (frame.date.dt.month == 12).astype(int)
    parts = []
    for y in YEARS:
        cutoff = frame.loc[frame.date.dt.year.eq(y - 1), 'date'].max()
        train = frame.loc[frame.date.dt.year.between(y - 3, y - 1)
                          & frame.exit_open_date.le(cutoff)
                          & np.isfinite(frame.ret_o2o)]
        scores, _ = window_scores(train, sorted(train.date.unique()), BASE + CANDIDATES)
        top2 = sorted(CANDIDATES, key=lambda f: (-scores[f]['total'], f))[:2]
        sub = frame.loc[vmap.eq(y), ['date', 'code', 'VAL_BP', 'SIZE_MV', *top2]].copy()
        sub['score'] = sub[['VAL_BP', 'SIZE_MV', *top2]].fillna(0.0).mean(axis=1)
        parts.append(sub[['date', 'code', 'score']])
        print(y, top2, flush=True)
    return pd.concat(parts, ignore_index=True)


def buffered_targets(ranked, hold, buffer):
    """Seasoned holdings survive while rank <= hold*buffer; new names need rank <= hold."""
    rows, prev = [], set()
    for signal, df in ranked.groupby('date'):
        df = df.sort_values('rank')
        r = df.set_index('code')['rank']
        kept = sorted([c for c in prev if c in r.index and r[c] <= hold * buffer], key=lambda c: r[c])
        chosen = kept[:hold]
        rest = [c for c in df.code if c not in set(chosen)]
        chosen += rest[:hold - len(chosen)]
        backups = [c for c in rest if c not in set(chosen)][:hold]
        order = chosen + backups
        part = df.set_index('code').loc[order].reset_index()
        part['score_rank'] = part['rank']
        part['rank'] = range(1, len(part) + 1)
        part['_o'] = range(len(part))
        rows.append(part.sort_values('_o').drop(columns='_o'))
        prev = set(chosen)
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = pd.read_csv(FAC / 'factor_matrix_z.csv', parse_dates=['date'])
    meta = pd.read_csv(FAC / 'pool_meta.csv', parse_dates=['date', 'entry_open_date', 'exit_open_date'])
    frame = meta.merge(z, on=['date', 'code'], how='left', validate='one_to_one')
    scores = build_scores(frame)
    scores.to_csv(OUT / 'scores_top2.csv', index=False, encoding='utf-8-sig', float_format='%.8g')

    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start='2019-01-01', end='2025-12-31', output_dir=str(OUT / 'bt'))
    events = pd.read_csv(DATA / '事件清单.csv', parse_dates=['last_date'])
    events = events.loc[events['市场'].eq('SH')].set_index('code')
    term = events.loc[events['类别'].eq('交易终止')]
    verified = {k: v for k, v in cfg['delisting'].items()}
    cfg['delisting'] = {code: verified.get(code, dict(date=str(pd.Timestamp(row.delist_date).date()),
                                                      source=str(row.delist_source)))
                        for code, row in term.iterrows() if code in verified or pd.notna(row.delist_date)}

    data, panel, signal_to_trade, days, quote, ev = load_inputs(WORK, cfg)
    sc = scores.loc[scores.date.isin(signal_to_trade.index), ['date', 'code', 'score']]
    ranked = rank_candidates(panel, signal_to_trade, sc)

    variants = {'hold20_buffer2.0': (20, 2.0), 'hold40_buffer2.0': (40, 2.0),
                'hold60_buffer2.0': (60, 2.0), 'hold20_buffer1.25': (20, 1.25)}
    targets = {n: buffered_targets(ranked, h, b) for n, (h, b) in variants.items()}
    codes = sorted(set().union(*[set(t.code) for t in targets.values()]))
    daily = load_daily(data, codes)
    print('codes', len(codes), flush=True)

    summary, results = [], {}
    for name, (hold, buffer) in variants.items():
        c = {**cfg, 'portfolio_size': hold}
        nav, *_ = engine_run(days, daily, panel, targets[name], quote, ev, c)
        nav.to_csv(OUT / f'nav_{name}.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
        m = risk_metrics(nav)
        results[name] = dict(nav=nav, m=m, yearly=yearly_returns(nav))
        summary.append(dict(variant=name, holdings=hold, buffer=buffer, **{k: round(v, 6) for k, v in m.items()}))
        print(name, {k: round(v, 4) for k, v in m.items()}, flush=True)

    pd.DataFrame(summary).to_csv(OUT / 'summary_buffer.csv', index=False, encoding='utf-8-sig')
    table = pd.DataFrame({k: v['yearly'] for k, v in results.items()})
    table.index.name = 'year'
    table.to_csv(OUT / 'yearly_buffer.csv', encoding='utf-8-sig')
    print(table.round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()

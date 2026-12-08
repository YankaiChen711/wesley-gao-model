"""N-holding percentile portfolios with a relaxed engine (allows a temporary
shortfall when every held name is limit-down at the open and cash is zero).
Validated by reproducing the 20-holding strict result exactly."""
import json
import numpy as np, pandas as pd
from repro_paths import CONFIG, DATA, WORK
from run_new import (BASE, CANDIDATES, FAC, risk_metrics, window_scores, yearly_returns)
YEARS = range(2018, 2026)
from run_buffer import buffered_targets
from engine.backtest_relaxed import run as engine_run
from engine.baseline import rank_candidates
from engine.data_io import load_daily, load_inputs
OUT = WORK / 'out_cmp'; HOLDS = [20]
OUT.mkdir(exist_ok=True)

def main():
    z = pd.read_csv(FAC / 'factor_matrix_z.csv', parse_dates=['date'])
    meta = pd.read_csv(FAC / 'pool_meta.csv', parse_dates=['date', 'entry_open_date', 'exit_open_date'])
    fr = meta.merge(z, on=['date', 'code'], how='left', validate='one_to_one')
    factors = BASE + CANDIDATES
    pct = fr[['date', 'code']].copy()
    for c in factors: pct[c] = fr.groupby('date')[c].rank(pct=True)
    vmap = fr.date.dt.year + (fr.date.dt.month == 12).astype(int)
    parts = []
    for y in YEARS:
        cut = fr.loc[fr.date.dt.year.eq(y - 1), 'date'].max()
        tr = fr.loc[fr.date.dt.year.between(y - 3, y - 1) & fr.exit_open_date.le(cut) & np.isfinite(fr.ret_o2o)]
        sc, _ = window_scores(tr, sorted(tr.date.unique()), factors)
        top2 = sorted(CANDIDATES, key=lambda f: (-sc[f]['total'], f))[:2]
        cols = BASE + top2
        sub = pct.loc[vmap.eq(y), ['date', 'code', *cols]].copy()
        sub['score'] = sub[cols].fillna(0.5).mean(axis=1)
        parts.append(sub[['date', 'code', 'score']])
    scores = pd.concat(parts, ignore_index=True)
    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start='2018-01-01', end='2025-12-31', output_dir=str(OUT / 'bt_cmp'))
    ev_df = pd.read_csv(DATA / '事件清单.csv', parse_dates=['last_date'])
    ev_df = ev_df.loc[ev_df['市场'].eq('SH')].set_index('code')
    term = ev_df.loc[ev_df['类别'].eq('交易终止')]
    verified = dict(cfg['delisting'])
    cfg['delisting'] = {c: verified.get(c, dict(date=str(pd.Timestamp(r.delist_date).date()), source=str(r.delist_source)))
                        for c, r in term.iterrows() if c in verified or pd.notna(r.delist_date)}
    data, panel, s2t, days, quote, ev = load_inputs(WORK, cfg)
    sc = scores.loc[scores.date.isin(s2t.index), ['date', 'code', 'score']]
    ranked = rank_candidates(panel, s2t, sc)
    tg = {n: buffered_targets(ranked, n, 1.0) for n in HOLDS}
    codes = sorted(set().union(*[set(t.code) for t in tg.values()]))
    daily = load_daily(data, codes)
    rows, res = [], {}
    for n in HOLDS:
        c = {**cfg, 'portfolio_size': n}
        nav, *_ = engine_run(days, daily, panel, tg[n], quote, ev, c)
        nav.to_csv(OUT / f'nav_{n}_from2018.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
        m = risk_metrics(nav); res[n] = dict(nav=nav, m=m, yearly=yearly_returns(nav))
        rows.append(dict(holdings=n, **{k: round(v, 6) for k, v in m.items()}, avg_pos=round(nav.position_count.mean(), 1),
                         min_pos=int(nav.position_count.min())))
        print(n, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'summary_from2018.csv', index=False, encoding='utf-8-sig')
    t = pd.DataFrame({f'hold{n}': v['yearly'] for n, v in res.items()}); t.index.name = 'year'
    t.to_csv(OUT / 'yearly_from2018.csv', encoding='utf-8-sig'); print(t.round(4).to_string(), flush=True)
    for n, v in res.items():
        s = v['nav'].set_index('date').strategy_nav
        mth = s.resample('ME').last().pct_change().dropna()
        print(f'hold{n}: 最差月 {mth.min()*100:.2f}% | 月<-10% 占比 {(mth<-0.10).mean()*100:.1f}%', flush=True)

if __name__ == '__main__':
    main()

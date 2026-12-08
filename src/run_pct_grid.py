"""Solve the holdings-count optimisation on a dense integer grid.

Same scores, same engine (relaxed variant, validated bit-for-bit at N=20),
same costs. Only portfolio_size changes.
"""
import json
import numpy as np, pandas as pd

from repro_paths import CONFIG, DATA, WORK
from run_new import (BASE, CANDIDATES, FAC, YEARS, risk_metrics, window_scores, yearly_returns)
from run_buffer import buffered_targets
from engine.backtest_relaxed import run as engine_run
from engine.baseline import rank_candidates
from engine.data_io import load_daily, load_inputs

OUT = WORK / 'out_grid'
OUT.mkdir(exist_ok=True)
HOLDS = [10, 15, 20, 25, 30, 35, 40, 50, 60, 80]


def build_scores():
    z = pd.read_csv(FAC / 'factor_matrix_z.csv', parse_dates=['date'])
    meta = pd.read_csv(FAC / 'pool_meta.csv', parse_dates=['date', 'entry_open_date', 'exit_open_date'])
    fr = meta.merge(z, on=['date', 'code'], how='left', validate='one_to_one')
    factors = BASE + CANDIDATES
    pct = fr[['date', 'code']].copy()
    for c in factors:
        pct[c] = fr.groupby('date')[c].rank(pct=True)
    vmap = fr.date.dt.year + (fr.date.dt.month == 12).astype(int)
    parts, plan = [], []
    for y in YEARS:
        cut = fr.loc[fr.date.dt.year.eq(y - 1), 'date'].max()
        tr = fr.loc[fr.date.dt.year.between(y - 3, y - 1) & fr.exit_open_date.le(cut) & np.isfinite(fr.ret_o2o)]
        sc, _ = window_scores(tr, sorted(tr.date.unique()), factors)
        top2 = sorted(CANDIDATES, key=lambda f: (-sc[f]['total'], f))[:2]
        cols = BASE + top2
        sub = pct.loc[vmap.eq(y), ['date', 'code', *cols]].copy()
        sub['score'] = sub[cols].fillna(0.5).mean(axis=1)
        parts.append(sub[['date', 'code', 'score']])
        plan.append(dict(year=y, factors='+'.join(top2),
                         bp=round(sc['VAL_BP']['total'], 1), size=round(sc['SIZE_MV']['total'], 1)))
    pd.DataFrame(plan).to_csv(OUT / 'plan_grid.csv', index=False, encoding='utf-8-sig')
    return pd.concat(parts, ignore_index=True)


def main():
    scores = build_scores()
    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start='2019-01-01', end='2025-12-31', output_dir=str(OUT / 'bt'))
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

    rows, monthly, yearly = [], {}, {}
    for n in HOLDS:
        c = {**cfg, 'portfolio_size': n}
        try:
            nav, *_ = engine_run(days, daily, panel, tg[n], quote, ev, c)
        except ArithmeticError as e:
            print(f'N={n} infeasible: {e}', flush=True)
            continue
        nav.to_csv(OUT / f'nav_{n}.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
        m = risk_metrics(nav)
        s = nav.set_index('date').strategy_nav
        mm = s.resample('ME').last().pct_change().dropna()
        monthly[n] = mm
        yearly[n] = yearly_returns(nav)
        ann = m['annualized']
        rows.append(dict(holdings=n, annualized=round(ann, 6), vol=round(m['vol'], 6),
                         sharpe=round(m['sharpe'], 6), max_dd=round(m['max_dd'], 6),
                         calmar=round(ann / m['max_dd'], 4),
                         turnover=round(m['turnover'], 6), fees=round(m['fees'], 2),
                         fee_pct=round(m['fees'] / 7 / nav.equity.mean(), 6),
                         worst_month=round(mm.min(), 6),
                         share_lt_10=round(float((mm < -0.10).mean()), 6),
                         avg_pos=round(nav.position_count.mean(), 1),
                         min_pos=int(nav.position_count.min())))
        print(n, rows[-1], flush=True)

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / 'summary_grid.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT / 'monthly_grid.csv', encoding='utf-8-sig')
    pd.DataFrame(yearly).to_csv(OUT / 'yearly_grid.csv', encoding='utf-8-sig')
    print('\n' + summ.round(4).to_string(index=False), flush=True)

    # ---- sub-period and rolling-window stability ----
    M = pd.DataFrame(monthly)
    seg = {'2019-2021': M.loc[:'2021-12'], '2022-2025': M.loc['2022-01':]}
    seg_rows = []
    for lab, blk in seg.items():
        for n in M.columns:
            r = blk[n].dropna()
            seg_rows.append(dict(period=lab, holdings=n,
                                 ann=round((1 + r).prod() ** (12 / len(r)) - 1, 6),
                                 sharpe=round(r.mean() * 12 / (r.std() * np.sqrt(12)), 4),
                                 mdd=round(float((1 - (1 + r).cumprod() / (1 + r).cumprod().cummax()).max()), 6)))
    pd.DataFrame(seg_rows).to_csv(OUT / 'subperiod_grid.csv', index=False, encoding='utf-8-sig')

    # rolling 36-month Sharpe rank: how often is each N in the top 2
    win_rows = []
    idx = M.index
    for i in range(len(idx) - 35):
        blk = M.iloc[i:i + 36]
        sh = blk.mean() * 12 / (blk.std() * np.sqrt(12))
        top = sh.sort_values(ascending=False).index[:2]
        win_rows.append(dict(end=str(idx[i + 35].date()), n_windows=1, **{f'top_{n}': int(n in top) for n in M.columns},
                             **{f'sh_{n}': round(float(sh[n]), 4) for n in M.columns}))
    W = pd.DataFrame(win_rows)
    W.to_csv(OUT / 'rolling36_grid.csv', index=False, encoding='utf-8-sig')
    hit = W[[c for c in W.columns if c.startswith('top_')]].sum()
    print('\n36 个月滚动窗口里进入夏普前二的次数（共 %d 窗）：' % len(W), flush=True)
    print(hit.rename(lambda x: x.replace('top_', 'N=')).to_string(), flush=True)


if __name__ == '__main__':
    main()

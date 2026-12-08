"""Three refinements on Top-2 selection, all at 20 holdings, no buffer.

  D  dedup  : rank by score, skip a candidate whose |cross-sectional rank corr|
              with an already-accepted factor exceeds 0.80 (kills fake diversification)
  T  thresh : take up to 2 factors with total score >= 60; if none qualify the year
              runs on BP + size only (no padding for the sake of filling slots)
  P  pct    : identical picks to Top-2, but the composite is built in percentile
              space (mean of within-month percentile ranks) instead of z-space

Reference row `ref_top2_z` reproduces the existing Top2+BP/Size result as a
consistency anchor. Everything else (universe, costs, engine, window) is untouched.
"""
import argparse
import json

import numpy as np
import pandas as pd

from repro_paths import CONFIG, DATA, WORK

from run_new import (BASE, CANDIDATES, FAC, YEARS, risk_metrics,
                     window_scores, yearly_returns)
from engine.backtest import run as engine_run
from engine.baseline import execution_candidates, rank_candidates
from engine.data_io import load_daily, load_inputs

OUT = WORK / 'out_trio'
CORR_GATE = 0.80
SCORE_GATE = 60.0
SCORE_GATE_TIGHT = 75.0


def window_corr(frame, months, factors):
    """Average cross-sectional rank correlation over the training months."""
    acc, cnt = None, 0
    for m in months:
        sub = frame.loc[frame.date.eq(m), factors]
        if len(sub) < 50:
            continue
        c = sub.rank().corr(min_periods=50).to_numpy()
        acc = c if acc is None else acc + c
        cnt += 1
    return pd.DataFrame(acc / cnt, index=factors, columns=factors) if cnt else None


def main(final_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    z = pd.read_csv(FAC / 'factor_matrix_z.csv', parse_dates=['date'])
    meta = pd.read_csv(FAC / 'pool_meta.csv', parse_dates=['date', 'entry_open_date', 'exit_open_date'])
    frame = meta.merge(z, on=['date', 'code'], how='left', validate='one_to_one')
    factors = BASE + CANDIDATES

    picks, plan = {'D': {}, 'T': {}, 'P': {}, 'T75': {}, 'TB': {}}, []
    for y in YEARS:
        cutoff = frame.loc[frame.date.dt.year.eq(y - 1), 'date'].max()
        train = frame.loc[frame.date.dt.year.between(y - 3, y - 1)
                          & frame.exit_open_date.le(cutoff)
                          & np.isfinite(frame.ret_o2o)]
        months = sorted(train.date.unique())
        scores, _ = window_scores(train, months, factors)
        corr = window_corr(train, months, factors)

        ranked = sorted(CANDIDATES, key=lambda f: (-scores[f]['total'], f))
        # D: greedy accept with a correlation gate
        keep = []
        for f in ranked:
            if len(keep) == 2:
                break
            if all(abs(corr.at[f, g]) < CORR_GATE for g in keep):
                keep.append(f)
        picks['D'][y] = keep
        # T: absolute score gate, no padding
        picks['T'][y] = [f for f in ranked if scores[f]['total'] >= SCORE_GATE][:2]
        # P: same names as the plain Top-2
        picks['P'][y] = ranked[:2]
        # T75 / TB: binding gates (60 never binds because every pick scores >= 68.7)
        picks['T75'][y] = [f for f in ranked if scores[f]['total'] >= SCORE_GATE_TIGHT][:2]
        base_gate = max(scores['VAL_BP']['total'], scores['SIZE_MV']['total'])
        picks['TB'][y] = [f for f in ranked if scores[f]['total'] > base_gate][:2]

        dropped = [f for f in ranked[:2] if f not in keep]
        plan.append(dict(
            validate_year=y, months=len(months),
            bp=round(scores['VAL_BP']['total'], 1), size=round(scores['SIZE_MV']['total'], 1),
            raw_top2=' > '.join(f'{f}({scores[f]["total"]:.1f})' for f in ranked[:2]),
            dedup='+'.join(keep) or '（无）',
            dedup_dropped='+'.join(dropped) or '—',
            dedup_corr=(f'{dropped[0]}-{keep[0]} {corr.at[dropped[0], keep[0]]:+.2f}'
                        if dropped else '—'),
            thresh='+'.join(picks['T'][y]) or '（无，仅BP+市值）',
            thresh_pass='+'.join(f for f in ranked[:2] if scores[f]['total'] >= SCORE_GATE) or '—',
            gate75='+'.join(picks['T75'][y]) or '（无，仅BP+市值）',
            gate_base='+'.join(picks['TB'][y]) or '（无，仅BP+市值）'))
        print(f'{y} raw={ranked[:2]} dedup={keep} (drop {dropped}) '
              f'thresh={picks["T"][y]} t75={picks["T75"][y]} tb={picks["TB"][y]}', flush=True)

    pd.DataFrame(plan).to_csv(OUT / 'plan_trio.csv', index=False, encoding='utf-8-sig')

    vmap = frame.date.dt.year + (frame.date.dt.month == 12).astype(int)
    pct = frame[['date', 'code']].copy()
    for c in factors:
        pct[c] = frame.groupby('date')[c].rank(pct=True)

    specs = {
        'ref_top2_z': (frame, 'P', 'z'),      # anchor: same as existing Top2+base
        'D_dedup_top2_z': (frame, 'D', 'z'),
        'T_thresh60_top2_z': (frame, 'T', 'z'),
        'T75_thresh75_top2_z': (frame, 'T75', 'z'),
        'TB_thresh_base_top2_z': (frame, 'TB', 'z'),
        'P_pct_top2': (pct, 'P', 'pct'),
    }
    score_pack, used = {}, {}
    for name, (fr, key, space) in specs.items():
        parts, nfac = [], {}
        for y in YEARS:
            cols = BASE + picks[key][y]
            sub = fr.loc[vmap.eq(y), ['date', 'code', *cols]].copy()
            sub['score'] = sub[cols].fillna(0.0 if space == 'z' else 0.5).mean(axis=1)
            parts.append(sub[['date', 'code', 'score']])
            nfac[y] = len(cols)
        s = pd.concat(parts, ignore_index=True)
        score_pack[name] = s
        used[name] = nfac
        s.to_csv(OUT / f'scores_{name}.csv', index=False, encoding='utf-8-sig', float_format='%.8g')

    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start='2019-01-01', end='2025-12-31',
               output_dir=str(OUT / 'bt'), portfolio_size=20)
    events = pd.read_csv(DATA / '事件清单.csv', parse_dates=['last_date'])
    events = events.loc[events['市场'].eq('SH')].set_index('code')
    term = events.loc[events['类别'].eq('交易终止')]
    verified = {k: v for k, v in cfg['delisting'].items()}
    cfg['delisting'] = {code: verified.get(code, dict(date=str(pd.Timestamp(row.delist_date).date()),
                                                      source=str(row.delist_source)))
                        for code, row in term.iterrows() if code in verified or pd.notna(row.delist_date)}

    data, panel, signal_to_trade, days, quote, ev = load_inputs(WORK, cfg)
    if final_only:
        score_pack = {'P_pct_top2': score_pack['P_pct_top2']}
    targets = {}
    for name, s in score_pack.items():
        sc = s.loc[s.date.isin(signal_to_trade.index), ['date', 'code', 'score']]
        targets[name] = execution_candidates(rank_candidates(panel, signal_to_trade, sc), 20, signal_to_trade)
    codes = sorted(set().union(*[set(t.code) for t in targets.values()]))
    daily = load_daily(data, codes)
    print('codes', len(codes), flush=True)

    summary, results = [], {}
    for name, tg in targets.items():
        nav, orders, *_ = engine_run(days, daily, panel, tg, quote, ev, cfg)
        if name == 'P_pct_top2':
            orders.to_csv(OUT / 'orders_top2.csv', index=False, encoding='utf-8-sig', float_format='%.12f')
        nav.to_csv(OUT / f'nav_{name}.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
        m = risk_metrics(nav)
        results[name] = dict(nav=nav, m=m, yearly=yearly_returns(nav))
        summary.append(dict(variant=name, **{k: round(v, 6) for k, v in m.items()}))
        print(name, {k: round(v, 4) for k, v in m.items()}, flush=True)

    pd.DataFrame(summary).to_csv(OUT / 'summary_trio.csv', index=False, encoding='utf-8-sig')
    table = pd.DataFrame({k: v['yearly'] for k, v in results.items()})
    table.index.name = 'year'
    table.to_csv(OUT / 'yearly_trio.csv', encoding='utf-8-sig')
    print(table.round(4).to_string(), flush=True)

    # style exposure
    m = panel.loc[panel.date.between('2018-12-28', '2025-11-30')].copy()
    m['mr'] = m.groupby('date').market_cap.rank(ascending=False)
    m['pr'] = m.groupby('date').pb.rank(ascending=False)
    m['n'] = m.groupby('date').code.transform('size')
    exp = []
    for name, s in score_pack.items():
        top = s.sort_values(['date', 'score'], ascending=[True, False]).groupby('date').head(20)[['date', 'code']]
        j = m.merge(top, on=['date', 'code'])
        row = dict(variant=name, size_pctile=round((j.mr / j.n).mean(), 3),
                   value_pctile=round((j.pr / j.n).mean(), 3),
                   cap_median_yi=round(j.market_cap.median() / 1e4, 1),
                   factors_used='/'.join(str(v) for v in used[name].values()))
        exp.append(row)
        print(row, flush=True)
    pd.DataFrame(exp).to_csv(OUT / 'exposure_trio.csv', index=False, encoding='utf-8-sig')

    # ---- validation: paper portfolio (no cost) vs actual engine, and beta vs CSI300
    print('\n=== paper vs actual ===', flush=True)
    chk = []
    for name, s in score_pack.items():
        top = s.loc[s.date.between('2018-12-28', '2025-11-30')] \
               .sort_values(['date', 'score'], ascending=[True, False]).groupby('date').head(20)[['date', 'code']]
        paper = meta.merge(top, on=['date', 'code']).groupby('entry_open_date').ret_o2o.mean()
        paper.index = paper.index.to_period('M')
        nav = results[name]['nav'].set_index('date').strategy_nav
        mth = nav.resample('ME').last().pct_change().dropna()
        mth.index = mth.index.to_period('M')
        j = pd.concat([mth, paper], axis=1, join='inner')
        j.columns = ['actual', 'paper']
        ret = nav.pct_change().dropna()
        csi = results[name]['nav'].set_index('date').csi300_nav.pct_change().dropna()
        cj = pd.concat([ret, csi], axis=1, join='inner')
        beta = np.cov(cj.iloc[:, 0], cj.iloc[:, 1])[0, 1] / np.var(cj.iloc[:, 1], ddof=1)
        row = dict(variant=name, corr_paper=round(j.actual.corr(j.paper), 3),
                   paper_ann=round((1 + j.paper).prod() ** (12 / len(j)) - 1, 4),
                   actual_ann=round((1 + j.actual).prod() ** (12 / len(j)) - 1, 4),
                   beta_csi300=round(beta, 3), corr_csi300=round(cj.iloc[:, 0].corr(cj.iloc[:, 1]), 3))
        chk.append(row)
        print(row, flush=True)
    pd.DataFrame(chk).to_csv(OUT / 'validate_trio.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-only', action='store_true', help='Backtest only the adopted 20-stock portfolio.')
    main(final_only=parser.parse_args().final_only)

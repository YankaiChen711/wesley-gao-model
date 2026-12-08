"""Rolling score-based factor selection with equal weighting.

Method (per user spec):
  For validation year Y (2019..2025), use the completed months of Y-3..Y-1 to score
  every candidate factor on the group's 100-point scheme. Keep the factors whose
  score exceeds that of the two baseline factors (SIZE_MV / VAL_BP). Equal-weight
  the kept factors (plus the two baselines in the main variant) and hold the top 20
  for the 12 months of Y. Chains 2019-2025 for the cumulative result.
"""
import json

import numpy as np
import pandas as pd

from repro_paths import CONFIG, DATA, WORK

from engine.backtest import run as engine_run
from engine.baseline import execution_candidates, rank_candidates
from engine.data_io import load_daily, load_inputs

FAC = WORK / 'factors'
OUT = WORK / 'out_new'
CANDIDATES = ['Alpha003', 'Alpha006', 'Alpha016', 'Alpha040', 'Alpha044', 'Alpha055',
              'MOM_REV20', 'VOL_STD60', 'VOL_IVOL', 'LIQ_TURN', 'LIQ_AMT20']
BASE = ['VAL_BP', 'SIZE_MV']
YEARS = range(2019, 2026)


def month_stats(frame, factors):
    """Per-month IC / group monotonicity / top-group membership for one month."""
    rows = {}
    label = frame.ret_o2o.to_numpy()
    ok = np.isfinite(label)
    for f in factors:
        z = frame[f].to_numpy()
        valid = ok & np.isfinite(z)
        n_pool = len(frame)
        if valid.sum() < 20:
            rows[f] = dict(n=int(valid.sum()), ic=np.nan, mono=np.nan, top=set(),
                            coverage=valid.sum() / n_pool)
            continue
        x, y = z[valid], label[valid]
        ic = pd.Series(x).rank().corr(pd.Series(y).rank())
        q = pd.qcut(pd.Series(x).rank(method='first'), 5, labels=False)
        means = pd.Series(y).groupby(q).mean()
        mono = means.rank().corr(pd.Series(means.index.values + 1).rank()) if len(means) == 5 else np.nan
        k = max(1, int(round(len(x) * 0.2)))
        top = set(frame.index[valid].to_numpy()[np.argsort(-x)[:k]])
        rows[f] = dict(n=int(valid.sum()), ic=ic, mono=mono, top=top, coverage=valid.sum() / n_pool)
    return rows


def score_factor(agg):
    """100-point scheme (coverage 10 / |RankIC| 25 / |ICIR| 25 / win 15 / mono 15 / turnover 10)."""
    cov = agg['coverage']
    ic = agg['ic']
    icir = agg['icir']
    win = agg['win']
    mono = agg['mono']
    turn = agg['turnover']
    s_cov = 10 if cov >= .95 else 8 if cov >= .90 else 6 if cov >= .80 else 4 if cov >= .60 else 0
    s_ic = 25 * min(1.0, abs(ic) / .05) if np.isfinite(ic) else 0
    s_icir = 25 * min(1.0, abs(icir) / 3.0) if np.isfinite(icir) else 0
    s_win = 15 * min(1.0, win / .60) if np.isfinite(win) else 0
    s_mono = 15 * min(1.0, max(0.0, mono) / .90) if np.isfinite(mono) else 0
    s_turn = 10 if turn < .30 else 10 * max(0.0, (.60 - turn) / .30) if np.isfinite(turn) else 5
    return dict(coverage_score=s_cov, ic_score=s_ic, icir_score=s_icir, win_score=s_win,
                mono_score=s_mono, turnover_score=s_turn,
                total=s_cov + s_ic + s_icir + s_win + s_mono + s_turn)


def window_scores(frame, months, factors):
    per_month = []
    prev_top = {f: None for f in factors}
    for m in months:
        sub = frame[frame.date.eq(m)].set_index('code')
        stats = month_stats(sub, factors)
        for f, st in stats.items():
            if prev_top[f] is not None and st['top']:
                inter = len(st['top'] & prev_top[f])
                st['turn'] = 1 - inter / max(len(st['top']), 1)
            else:
                st['turn'] = np.nan
            prev_top[f] = st['top'] or prev_top[f]
        per_month.append(stats)
    out = {}
    for f in factors:
        ics = np.array([s[f]['ic'] for s in per_month], dtype=float)
        monos = np.array([s[f]['mono'] for s in per_month], dtype=float)
        turns = np.array([s[f]['turn'] for s in per_month], dtype=float)
        covs = np.array([s[f]['coverage'] for s in per_month], dtype=float)
        ic_mean = np.nanmean(ics)
        ic_std = np.nanstd(ics, ddof=1)
        agg = dict(coverage=np.nanmean(covs), ic=ic_mean,
                   icir=ic_mean / ic_std * np.sqrt(12) if ic_std > 0 else np.nan,
                   win=np.nanmean(ics > 0), mono=np.nanmean(monos), turnover=np.nanmean(turns))
        out[f] = {**agg, **score_factor(agg), 'months': int(np.isfinite(ics).sum())}
    return out, per_month


def yearly_returns(nav):
    s = nav.set_index('date').strategy_nav
    end = s.groupby(s.index.year).last()
    start = end.shift(1)
    start.iloc[0] = s.iloc[0]
    return (end / start - 1)


def risk_metrics(nav):
    values = nav.strategy_nav.to_numpy()
    path = np.r_[1.0, values]
    ch = path[1:] / path[:-1] - 1
    vol = np.std(ch, ddof=1) * np.sqrt(252)
    dd = 1 - path / np.maximum.accumulate(path)
    return dict(end_nav=float(path[-1]), cumulative=float(path[-1] - 1),
                annualized=float(path[-1] ** (252 / len(ch)) - 1), vol=float(vol),
                sharpe=float(np.mean(ch) * 252 / vol), max_dd=float(dd.max()),
                turnover=float(nav.one_way_turnover.sum() * 252 / len(values)),
                fees=float(nav.fees.sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = pd.read_csv(FAC / 'factor_matrix_z.csv', parse_dates=['date'])
    meta = pd.read_csv(FAC / 'pool_meta.csv', parse_dates=['date', 'entry_open_date', 'exit_open_date'])
    frame = meta.merge(z, on=['date', 'code'], how='left', validate='one_to_one')
    factors = BASE + CANDIDATES

    # ---- 1. rolling scores + selection, reported per window
    plan_rows, score_rows, best_by_year = [], [], {}
    combo = {}
    for y in YEARS:
        cutoff = frame.loc[frame.date.dt.year.eq(y - 1), 'date'].max()
        train = frame.loc[frame.date.dt.year.between(y - 3, y - 1)
                          & frame.exit_open_date.le(cutoff)
                          & np.isfinite(frame.ret_o2o)]
        months = sorted(train.date.unique())
        scores, _ = window_scores(train, months, factors)
        for f, s in scores.items():
            score_rows.append(dict(validate_year=y, factor=f, window_months=len(months), **{k: v for k, v in s.items() if k != 'months'}))
        base_strict = min(scores['VAL_BP']['total'], scores['SIZE_MV']['total'])
        base_loose = max(scores['VAL_BP']['total'], scores['SIZE_MV']['total'])
        pick_strict = [f for f in CANDIDATES if scores[f]['total'] > base_loose]
        pick_loose = [f for f in CANDIDATES if scores[f]['total'] > base_strict]
        combo[y] = dict(strict=pick_strict, loose=pick_loose)
        best_by_year[y] = max(CANDIDATES, key=lambda f: scores[f]['total'])
        plan_rows.append(dict(validate_year=y, train_window=f'{y-3}-{y-1}', months=len(months),
                              score_bp=round(scores['VAL_BP']['total'], 2),
                              score_size=round(scores['SIZE_MV']['total'], 2),
                              picked_strict='+'.join(pick_strict) or '（无）',
                              picked_loose='+'.join(pick_loose) or '（无）'))
        print(y, len(months), 'BP', round(scores['VAL_BP']['total'], 1),
              'SIZE', round(scores['SIZE_MV']['total'], 1),
              '| strict', pick_strict, '| loose', pick_loose, flush=True)

    pd.DataFrame(plan_rows).to_csv(OUT / 'rolling_plan.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(score_rows).to_csv(OUT / 'factor_scores.csv', index=False, encoding='utf-8-sig')

    # ---- 2. score series for the 2019-2025 chain
    variants = {'A_strict_with_base': ('strict', True),
                'B_loose_with_base': ('loose', True),
                'C_strict_only_new': ('strict', False)}
    vmap = frame.date.dt.year + (frame.date.dt.month == 12).astype(int)
    score_pack = {}
    for name, (rule, with_base) in variants.items():
        parts = []
        for y in YEARS:
            cols = (BASE if with_base else []) + combo[y][rule]
            cols = [c for c in cols if c]
            if not cols:
                cols = [best_by_year[y]]
                print(f'{y}: {name} 无因子入选，回退到 {best_by_year[y]}', flush=True)
            sub = frame.loc[vmap.eq(y), ['date', 'code', *cols]].copy()
            sub['score'] = sub[cols].fillna(0.0).mean(axis=1)
            sub['n_factors'] = len(cols)
            parts.append(sub[['date', 'code', 'score', 'n_factors']])
        s = pd.concat(parts, ignore_index=True)
        score_pack[name] = s
        s.to_csv(OUT / f'scores_{name}.csv', index=False, encoding='utf-8-sig', float_format='%.8g')

    # ---- 3. engine backtest
    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start='2019-01-01', end='2025-12-31',
               output_dir=str(OUT / 'bt'), portfolio_size=20)
    events = pd.read_csv(DATA / '事件清单.csv', parse_dates=['last_date'])
    events = events.loc[events['市场'].eq('SH')].set_index('code')
    term = events.loc[events['类别'].eq('交易终止')]
    verify = pd.DataFrame([{'code': k, 'date': v['date'], 'source': v['source']}
                           for k, v in cfg['delisting'].items()])
    verified = {r.code: r for r in verify.itertuples()}
    delisting = {}
    for code, row in term.iterrows():
        if code in verified:
            delisting[code] = dict(date=verified[code].date, source=verified[code].source)
        elif pd.notna(row.delist_date):
            delisting[code] = dict(date=str(pd.Timestamp(row.delist_date).date()),
                                   source=str(row.delist_source))
    cfg['delisting'] = delisting

    # one load_inputs / one daily load for all variants
    data, panel, signal_to_trade, days, quote, ev = load_inputs(WORK, cfg)
    all_targets = {}
    for name, s in score_pack.items():
        sc = s.loc[s.date.isin(signal_to_trade.index), ['date', 'code', 'score']]
        ranked = rank_candidates(panel, signal_to_trade, sc)
        all_targets[name] = execution_candidates(ranked, 20, signal_to_trade)
    codes = sorted(set().union(*[set(t.code) for t in all_targets.values()]))
    daily = load_daily(data, codes)
    print('candidate codes', len(codes), flush=True)

    results, summaries = {}, []
    for name, targets in all_targets.items():
        nav, orders, positions, terminal, chosen, skipped = engine_run(
            days, daily, panel, targets, quote, ev, cfg)
        nav.to_csv(OUT / f'nav_{name}.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
        m = risk_metrics(nav)
        yr = yearly_returns(nav)
        results[name] = dict(nav=nav, metrics=m, yearly=yr)
        summaries.append(dict(variant=name, **{k: round(v, 6) for k, v in m.items()}))
        print(name, {k: round(v, 4) for k, v in m.items()}, flush=True)
        pd.DataFrame([{'year': y, 'return': round(r, 6)} for y, r in yr.items()]).to_csv(
            OUT / f'yearly_{name}.csv', index=False, encoding='utf-8-sig')

    pd.DataFrame(summaries).to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')

    # ---- 4. yearly table across variants + csi300
    table = pd.DataFrame({k: v['yearly'] for k, v in results.items()})
    csi = results['A_strict_with_base']['nav'].set_index('date').csi300_nav
    cend = csi.groupby(csi.index.year).last()
    cstart = cend.shift(1)
    cstart.iloc[0] = csi.iloc[0]
    table['CSI300'] = cend / cstart - 1
    table.index.name = 'year'
    table.to_csv(OUT / 'yearly_all.csv', encoding='utf-8-sig')
    print(table.round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()

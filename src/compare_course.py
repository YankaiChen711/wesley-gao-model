"""Head-to-head comparison: adopted 20-holding percentile model vs the course baselines.

All risk metrics use daily returns (rf = 0); Sharpe = mean(daily)*252 / std(daily)*sqrt(252),
identical to the engine's risk_metrics so numbers reconcile with earlier deliverables.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from repro_paths import REPO, WORK


def inputs(reference):
    if reference:
        return ((REPO / 'results/backtest/nav_model_pct20.csv',
                 REPO / 'results/backtest/nav_fixedrank.csv'),
                (REPO / 'results/backtest/nav_model_pct20_from2018.csv',
                 REPO / 'results/backtest/nav_fixedrank_from2018.csv'))
    return ((WORK / 'out_trio/nav_P_pct_top2.csv', WORK / 'baseline_2019/nav.csv'),
            (WORK / 'out_cmp/nav_20_from2018.csv', WORK / 'baseline_2018/nav.csv'))


def load(path):
    return pd.read_csv(path, parse_dates=['date']).set_index('date').sort_index()


def stats(d, start, end, bench_ret=None):
    d = d.loc[start:end]
    nav, csi = d.strategy_nav, d.csi300_nav
    p = np.r_[1.0, nav.to_numpy()]
    ch = p[1:] / p[:-1] - 1
    vol = ch.std(ddof=1) * np.sqrt(252)
    ann = p[-1] ** (252 / len(ch)) - 1
    sharpe = ch.mean() * 252 / vol
    dd = 1 - p / np.maximum.accumulate(p)

    cp = np.r_[1.0, csi.to_numpy()]
    cch = cp[1:] / cp[:-1] - 1
    cann = cp[-1] ** (252 / len(cch)) - 1

    m = nav.resample('ME').last().pct_change().dropna()
    cm = csi.resample('ME').last().pct_change().dropna()
    same = pd.concat([pd.Series(ch, index=d.index), pd.Series(cch, index=d.index)], axis=1).dropna()
    same.columns = ['s', 'm']
    beta = np.cov(same.s, same.m)[0, 1] / np.var(same.m, ddof=1)
    up = same.s[same.m > 0].mean() / same.m[same.m > 0].mean()
    dn = same.s[same.m < 0].mean() / same.m[same.m < 0].mean()

    fees = d.fees.sum()
    turn = d.one_way_turnover.sum() * 252 / len(d)
    act = (m - cm).dropna()
    row = dict(
        cumulative=p[-1] - 1, annualized=ann, vol=vol, sharpe=sharpe,
        max_dd=dd.max(), calmar=ann / dd.max(), turnover=turn, fees=fees,
        fee_pct=fees / (len(d) / 252) / d.equity.mean(),
        worst_month=m.min(), best_month=m.max(), win_rate=(m > 0).mean(),
        beta=beta, corr=same.s.corr(same.m), up_capture=up, down_capture=dn,
        excess_ann=ann - cann, te_index=act.std() * np.sqrt(12),
        ir_index=act.mean() * 12 / (act.std() * np.sqrt(12)),
        months=len(m), days=len(d),
    )
    if bench_ret is not None:
        rel = (m - bench_ret.reindex(m.index)).dropna()
        row['rel_ann'] = (1 + rel).prod() ** (12 / len(rel)) - 1
        row['te_strategy'] = rel.std() * np.sqrt(12)
        row['ir_strategy'] = rel.mean() * 12 / (rel.std() * np.sqrt(12))
        row['beat_months'] = (rel > 0).mean()
    return row, m


def build(strats, start, end, label, output):
    rows, navs, rets = [], {}, {}
    base_ret = None
    for k, (p, name) in strats.items():
        d = load(p)
        _, m = stats(d, start, end)
        rets[k] = m
        if k == 'fixedrank':
            base_ret = m
    for k, (p, name) in strats.items():
        d = load(p)
        s, _ = stats(d, start, end, None if k == 'fixedrank' else base_ret)
        navs[k] = d.strategy_nav.loc[start:end]
        rows.append(dict(key=k, name=name, **s))
    t = pd.DataFrame(rows).set_index('key')
    t.to_csv(output / f'compare_{label}.csv', encoding='utf-8-sig')
    print(f'\n===== {label}（{start} ~ {end}）=====')
    show = pd.DataFrame({
        '累计%': (t.cumulative * 100).round(1), '年化%': (t.annualized * 100).round(2),
        '波动%': (t.vol * 100).round(2), '夏普': t.sharpe.round(3),
        '回撤%': (t.max_dd * 100).round(2), 'Calmar': t.calmar.round(3),
        '换手%': (t.turnover * 100).round(0), '费用万': (t.fees / 1e4).round(1),
        '最差月%': (t.worst_month * 100).round(2), '月胜率%': (t.win_rate * 100).round(1),
        'β': t.beta.round(2), '年化超额pp': (t.excess_ann * 100).round(2),
        '信息比': t.ir_index.round(2), '下行捕获': t.down_capture.round(2),
    })
    print(show.to_string())
    extra = t[['ir_strategy', 'te_strategy', 'beat_months', 'rel_ann']]
    print('\n相对固定排名：')
    print(pd.DataFrame({'信息比': extra.ir_strategy.round(2), '跟踪误差%': (extra.te_strategy * 100).round(2),
                        '月胜率%': (extra.beat_months * 100).round(1),
                        '年化超额pp': (extra.rel_ann * 100).round(2)}).to_string())

    yr = {}
    for k, s in navs.items():
        e = s.groupby(s.index.year).last(); st = e.shift(1); st.iloc[0] = s.iloc[0]
        yr[k] = e / st - 1
    Y = pd.DataFrame(yr); Y.index.name = 'year'
    Y.to_csv(output / f'yearly_{label}.csv', encoding='utf-8-sig')
    print('\n逐年 %：')
    print((Y * 100).round(1).to_string())
    pd.concat(rets, axis=1).to_csv(output / f'monthly_{label}.csv', encoding='utf-8-sig')
    return t, Y, rets


def bootstrap_diff(a, b, n=4000, L=6, seed=20261205):
    rng = np.random.default_rng(seed)
    j = pd.concat([a, b], axis=1, join='inner').dropna()
    A, B = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
    T = len(A)
    d_ann, d_sh, d_dd = [], [], []
    for _ in range(n):
        idx = []
        while sum(len(x) for x in idx) < T:
            s0 = rng.integers(0, T - L + 1)
            idx.append(np.arange(s0, min(s0 + L, T)))
        i = np.concatenate(idx)[:T]
        xa, xb = A[i], B[i]
        na, nb = np.cumprod(1 + xa), np.cumprod(1 + xb)
        d_ann.append(na[-1] ** (12 / T) - 1 - (nb[-1] ** (12 / T) - 1))
        d_sh.append(xa.mean() / xa.std() - xb.mean() / xb.std())
        d_dd.append((1 - na / np.maximum.accumulate(na)).max() - (1 - nb / np.maximum.accumulate(nb)).max())
    out = {}
    for lab, arr in [('ann', d_ann), ('sharpe', d_sh), ('mdd', d_dd)]:
        arr = np.array(arr)
        out[lab] = dict(mean=float(arr.mean()), p_gt0=float((arr > 0).mean()),
                        lo=float(np.percentile(arr, 5)), hi=float(np.percentile(arr, 95)))
    return out, len(j)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', action='store_true', help='Read the included daily NAV snapshots.')
    parser.add_argument('--output', type=Path, help='Alternative output directory.')
    args = parser.parse_args()
    output = args.output if args.output else WORK / ('reference_comparison' if args.reference else 'comparison')
    output.mkdir(parents=True, exist_ok=True)
    windows = (('2019', '2019-01-01'), ('2018', '2018-01-02'))
    for (model, baseline), (year, start) in zip(inputs(args.reference), windows, strict=True):
        strats = {'pct20': (model, '百分位 Top2 · 20 只'), 'fixedrank': (baseline, '课堂固定排名')}
        _, _, returns = build(strats, start, '2025-12-31', f'{year}_2025', output)
        if year == '2019':
            result, months = bootstrap_diff(returns['pct20'], returns['fixedrank'])
            pd.DataFrame(result).T.assign(months=months).to_csv(output / 'bootstrap_vs_fixedrank.csv',
                                                               encoding='utf-8-sig')


if __name__ == '__main__':
    main()

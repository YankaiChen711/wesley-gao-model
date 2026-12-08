"""Analyse the holdings-count grid: objectives, stability, paired bootstrap."""
import numpy as np, pandas as pd

from repro_paths import WORK

OUT = WORK / 'out_grid'
summ = pd.read_csv(OUT / 'summary_grid.csv', encoding='utf-8-sig').set_index('holdings')
M = pd.read_csv(OUT / 'monthly_grid.csv', index_col=0, parse_dates=True)
M.columns = [int(c) for c in M.columns]
M = M.dropna(how='any')          # common sample, so comparisons are paired
NS = list(M.columns)

def sharpe(x):
    return x.mean() * 12 / (x.std() * np.sqrt(12))

def ann(x):
    return (1 + x).prod() ** (12 / len(x)) - 1

def mdd(x):
    nav = (1 + x).cumprod()
    return float((1 - nav / nav.cummax()).max())

print('=== A. 目标函数不同的最优解 ===')
tab = pd.DataFrame({
    '年化%': (summ.annualized * 100).round(2),
    '波动%': (summ.vol * 100).round(2),
    '夏普': summ.sharpe.round(3),
    '最大回撤%': (summ.max_dd * 100).round(2),
    'Calmar': summ.calmar.round(3),
    '换手%': (summ.turnover * 100).round(0),
    '费用率%': (summ.fee_pct * 100).round(2),
    '最差月%': (summ.worst_month * 100).round(2),
})
print(tab.to_string())
for k in ['年化%', '夏普', 'Calmar', '费用率%']:
    best = tab[k].idxmax() if k != '费用率%' else tab[k].idxmin()
    print(f'  按 {k} 最优 → N={best} ({tab.loc[best, k]})')

# ranks (1 = best) averaged
rk = pd.DataFrame({
    'ann': tab['年化%'].rank(ascending=False),
    'sharpe': tab['夏普'].rank(ascending=False),
    'calmar': tab['Calmar'].rank(ascending=False),
    'cost': tab['费用率%'].rank(ascending=True),
    'dd': tab['最大回撤%'].rank(ascending=True),
})
rk['mean_rank'] = rk.mean(axis=1)
print('\n=== B. 五项指标平均排名（越小越好） ===')
print(rk.round(2).sort_values('mean_rank').to_string())

print('\n=== C. 分段稳定性 ===')
segs = {'2019-2021': M.loc[:'2021-12'], '2022-2025': M.loc['2022-01':]}
print('年化%:')
print(pd.DataFrame({lab: {n: round(ann(blk[n]) * 100, 2) for n in NS} for lab, blk in segs.items()}).to_string())
print('夏普:')
print(pd.DataFrame({lab: {n: round(sharpe(blk[n]), 3) for n in NS} for lab, blk in segs.items()}).to_string())

print('\n=== D. 配对块自助法（同一块同时喂给所有 N，2000 次） ===')
rng = np.random.default_rng(20261202)
L = 6
vals = {n: M[n].to_numpy() for n in NS}
T = len(M)
best_sh, best_ann, best_cal = {n: 0 for n in NS}, {n: 0 for n in NS}, {n: 0 for n in NS}
d_sh = {n: [] for n in NS}
for _ in range(2000):
    pick = []
    while sum(len(p) for p in pick) < T:
        s = rng.integers(0, T - L + 1)
        pick.append(np.arange(s, min(s + L, T)))
    idx = np.concatenate(pick)[:T]
    sh, an, ca = {}, {}, {}
    for n in NS:
        x = vals[n][idx]
        sh[n] = sharpe(pd.Series(x)); an[n] = ann(pd.Series(x)); ca[n] = an[n] / mdd(pd.Series(x))
    best_sh[max(sh, key=sh.get)] += 1
    best_ann[max(an, key=an.get)] += 1
    best_cal[max(ca, key=ca.get)] += 1
    for n in NS:
        d_sh[n].append(sh[n])
bs = pd.DataFrame({
    'P(夏普最优)%': {n: round(best_sh[n] / 20, 1) for n in NS},
    'P(年化最优)%': {n: round(best_ann[n] / 20, 1) for n in NS},
    'P(Calmar最优)%': {n: round(best_cal[n] / 20, 1) for n in NS},
    '夏普均值': {n: round(float(np.mean(d_sh[n])), 3) for n in NS},
    '夏普5%分位': {n: round(float(np.percentile(d_sh[n], 5)), 3) for n in NS},
    '夏普95%分位': {n: round(float(np.percentile(d_sh[n], 95)), 3) for n in NS},
})
print(bs.to_string())
bs.to_csv(OUT / 'bootstrap_grid.csv', encoding='utf-8-sig')

print('\n=== E. 与 N=20 的配对差异（夏普） ===')
base = np.array(d_sh[20])
rows = []
for n in NS:
    if n == 20:
        continue
    dif = np.array(d_sh[n]) - base
    rows.append(dict(N=n, diff_mean=round(dif.mean(), 3),
                     p_gt0=round(float((dif > 0).mean()), 3),
                     lo=round(float(np.percentile(dif, 5)), 3), hi=round(float(np.percentile(dif, 95)), 3)))
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT / 'paired_vs20.csv', index=False, encoding='utf-8-sig')

print('\n=== F. 逐月收益相关性（策略同源程度） ===')
print(M.corr().loc[[20, 35, 50, 60], [20, 35, 50, 60, 80]].round(3).to_string())

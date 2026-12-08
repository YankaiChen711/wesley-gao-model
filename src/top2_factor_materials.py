"""Reproduce factor exhibits for the November 30 percentile Top2 model."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from repro_paths import WORK
from top2_factor_charts import make_charts


BASE = ['VAL_BP', 'SIZE_MV']
CARDS = {
    'VAL_BP': ('账面市值比', '1 / PB', '月末 PB，要求有限且大于零', 'PB 越低分越高，衡量相对于账面价值的估值。'),
    'SIZE_MV': ('小市值', '-ln(总市值)', '月末正总市值', '市值越小分越高。市值单位始终保持一致。'),
    'Alpha003': ('开盘价与成交量名次', '-Corr₁₀(Rank(O), Rank(V))', '复权开盘价、成交量｜10 日', '开盘价名次和成交量名次的联动越偏负，因子值越高。'),
    'Alpha006': ('开盘价与成交量相关性', '-Corr₁₀(O, V)', '复权开盘价、成交量｜10 日', '直接用原序列衡量开盘价与成交量的反向联动。'),
    'Alpha016': ('最高价与成交量名次协方差', '-Rank(Cov₅(Rank(H), Rank(V)))', '复权最高价、成交量｜5 日', '最高价与成交量名次的协方差越小，因子值越高。'),
    'Alpha040': ('最高价波动与量价联动', '-Rank(Std₁₀(H)) × Corr₁₀(H, V)', '复权最高价、成交量｜10 日', '将最高价波动名次与最高价和成交量的反向相关结合。'),
    'Alpha044': ('最高价与成交量名次相关性', '-Corr₅(H, Rank(V))', '复权最高价、成交量｜5 日', '最高价与成交量名次越偏负相关，因子值越高。'),
    'Alpha055': ('区间位置与成交量名次', '-Corr₆(Rank((C − Min₁₂(L)) / (Max₁₂(H) − Min₁₂(L))), Rank(V))',
                 '复权最高、最低、收盘价及成交量｜12 日区间＋6 日相关', '先算收盘价在近期区间中的位置，再衡量其与成交量名次的反向联动。'),
    'MOM_REV20': ('20 日反转', '1 − ∏(1 + rᵢ)，i 为最近 20 个交易日', '日复权收益率｜20 日', '过去累计收益越低，反转分越高。'),
    'VOL_STD60': ('60 日总波动率', '-Std₆₀(r)', '日复权收益率｜60 日', '总波动越小，因子值越高。'),
    'VOL_IVOL': ('60 日特质波动率', '-Std₆₀(r) × √(1 − Corr₆₀(r, rₘ)²)', '股票日复权收益、沪深 300 价格指数日收益｜60 日', '剔除与沪深 300 线性联动后的波动越小，因子值越高。'),
    'LIQ_TURN': ('成交额换手代理', '-ln(日成交额 / (流通市值 × 10000))', '当日成交额（元）、流通市值（万元）', '成交额占流通市值的比例越低，因子值越高。市值口径冲突时留空。'),
    'LIQ_AMT20': ('成交额 20 日反转', '1 − MA₂₀(日成交额) / Delay₂₀(MA₂₀(日成交额))', '日成交额｜相邻两个 20 日窗口', '近期成交额相对前期收缩越明显，因子值越高。'),
}


def monthly(frame, factors, value, end_date):
    work = frame.loc[frame[end_date].le('2025-12-31') & np.isfinite(frame[value])]
    rows, tops = [], {}
    for date, month in work.groupby('date', sort=True):
        for name in factors:
            subset = month.loc[np.isfinite(month[name]), ['code', name, value]]
            x, y = subset[name].reset_index(drop=True), subset[value].reset_index(drop=True)
            coverage = len(subset) / len(month)
            ic, mono, group = np.nan, np.nan, [np.nan] * 5
            if len(x) >= 20:
                ic = x.rank().corr(y.rank())
                buckets = pd.qcut(x.rank(method='first'), 5, labels=False)
                means = y.groupby(buckets).mean()
                group = means.tolist()
                mono = means.rank().corr(pd.Series(means.index.values + 1).rank())
                top_count = max(1, round(len(x) * .2))
                tops[(date, name)] = set(subset.code.to_numpy()[np.argsort(-x.to_numpy())[:top_count]])
            rows.append(dict(date=date, factor=name, n_pool=len(month), n=len(x), cov=coverage, ic=ic,
                             mono=mono, **dict(zip(['q1','q2','q3','q4','q5'], group))))
    result = pd.DataFrame(rows)
    result['spread'] = result.q5 - result.q1
    return result, tops


def points(cov, ic, ir, win, mono, turn):
    return [
        int(np.select([cov >= .95, cov >= .90, cov >= .80, cov >= .60], [10, 8, 6, 4])),
        25 * min(1, abs(ic) / .05) if np.isfinite(ic) else 0,
        25 * min(1, abs(ir) / 3) if np.isfinite(ir) else 0,
        15 * min(1, win / .60),
        15 * min(1, max(0, mono) / .90) if np.isfinite(mono) else 0,
        10 * max(0, min(1, (.60 - turn) / .30)) if np.isfinite(turn) else 5,
    ]


POINTS = ['s_cov', 's_ic', 's_ir', 's_win', 's_mono', 's_turn']


def summarize(rows, tops):
    output = []
    for factor, block in rows.groupby('factor', sort=False):
        former, turnover = None, []
        for day in block.date:
            current = tops.get((day, factor))
            if current:
                if former is not None:
                    turnover.append(1 - len(former & current) / len(current))
                former = current
        cov, ic, sd = block['cov'].mean(), block.ic.mean(), block.ic.std(ddof=1)
        ir = ic * np.sqrt(12) / sd if sd > 0 else np.nan
        win, mono = block.ic.gt(0).mean(), block.mono.mean()
        turn = np.mean(turnover) if turnover else np.nan
        score = points(cov, ic, ir, win, mono, turn)
        output.append(dict(factor=factor, total=sum(score), coverage=cov, ic=ic, icir=ir, win=win,
                           mono=mono, turnover=turn, months=len(block), valid_ic=int(block.ic.notna().sum()),
                           **dict(zip(POINTS, score)), **block[['q1','q2','q3','q4','q5','spread']].mean().to_dict()))
    return pd.DataFrame(output).set_index('factor')


def rolling(frame, factors, rows, tops, label_exit, label):
    plan, all_points = [], {}
    for y in range(2018, 2026):
        cutoff = frame.loc[frame.date.dt.year.eq(y-1), 'date'].max()
        before = frame.date.dt.year.between(y-3, y-1) & frame[label_exit].le(cutoff) & np.isfinite(frame[label])
        dates = frame.loc[before, 'date'].unique()
        assert len(dates) == 34
        assert frame.loc[frame.date.isin(dates) & np.isfinite(frame[label]), label_exit].le(cutoff).all()
        score = summarize(rows.loc[rows.date.isin(dates)], tops)
        first, second = sorted(factors, key=lambda f: (-score.at[f, 'total'], f))[:2]
        restricted = frame.loc[before, ['date', first, second]]
        corr = np.mean([v[[first, second]].rank().corr(min_periods=50).iloc[0, 1]
                        for _, v in restricted.groupby('date')])
        plan.append(dict(year=y, train_start=y-3, train_end=y-1, cutoff=cutoff,
                         last_signal=pd.Timestamp(max(dates)), months=len(dates), n_labels=int(before.sum()),
                         first=first, score1=score.at[first,'total'], second=second, score2=score.at[second,'total'],
                         correlation=corr, bp=score.at['VAL_BP','total'], size=score.at['SIZE_MV','total']))
        all_points[y] = score
    return pd.DataFrame(plan).set_index('year'), all_points


def save(frame, path, index=False):
    frame.to_csv(path, index=index, encoding='utf-8-sig', float_format='%.8f')


def card_write(path, plan):
    intro = ['# 百分位 Top2 因子说明卡', '',
             '每月末在合格股票池对四项信号分别排百分位，平均作为综合分。低 PB、小市值固定，各占 25%。两个滚动入选因子也各占 25%。缺失信号的百分位以 0.5 计。调仓目标为综合分前 20 只，每只 5%。',
             '', '公式中的 O、H、L、C 分别是日复权开盘、最高、最低和收盘价。V 为成交量，r 为股票日复权收益，rₘ 为沪深 300 价格指数日收益。Rank 表示同日横截面平均名次，Corr、Cov、Std、Max、Min 和 MA 下标表示交易日窗口。月末因子先做截面 MAD 缩尾与标准化，再取池内百分位。',
             '', '量价因子公式来源为 Kakushadze《101 Formulaic Alphas》及组内 Python 适配。其余因子按组内交付包的定义。所有因子按原公式方向使用，高值进入高百分位。', '']
    body = []
    for name, (title, formula, data, meaning) in CARDS.items():
        years = plan.index[plan['first'].eq(name) | plan['second'].eq(name)].tolist()
        role = '固定基准维度' if name in BASE else ('入选年份 ' + '、'.join(map(str, years)) if years else '滚动候选')
        body.extend([f'## {name} {title}', '', f'**公式** `{formula}`', '', f'**输入与窗口** {data}',
                     '', f'**含义** {meaning}', '', f'**模型角色** {role}', ''])
    path.write_text('\n'.join(intro + body), encoding='utf-8')


def run(factor_dir, backtest, repaired_monthly, output):
    output.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(factor_dir / 'pool_meta.csv', parse_dates=['date','entry_open_date','exit_open_date'])
    matrix = pd.read_csv(factor_dir / 'factor_matrix_z.csv', parse_dates=['date'])
    frame = meta.merge(matrix, on=['date','code'], validate='one_to_one', sort=False)
    reference = pd.read_csv(backtest / 'plan_trio.csv').set_index('validate_year')
    packed = pd.read_csv(backtest / 'scores_P_pct_top2.csv', parse_dates=['date'])
    assert len(frame) == 170569
    print('读取 v12 沪市月末因子矩阵，共 170,569 行。', flush=True)
    factors = [name for name in CARDS if name not in BASE]
    original, tops = monthly(frame, list(CARDS), 'ret_o2o', 'exit_open_date')
    plan, points_by_year = rolling(frame, factors, original, tops, 'exit_open_date', 'ret_o2o')
    for year, row in reference.iterrows():
        ours = plan.loc[year]
        assert f'{ours["first"]}({ours.score1:.1f}) > {ours["second"]}({ours.score2:.1f})' == row.raw_top2
        assert round(ours.bp, 1) == row.bp and round(ours['size'],1) == row['size']
    pct = frame.groupby('date')[list(CARDS)].rank(pct=True)
    mapped = frame.date.dt.year + frame.date.dt.month.eq(12).astype(int)
    rebuilt = []
    for year, row in plan.iterrows():
        mask = mapped.eq(year)
        rebuilt.append(frame.loc[mask,['date','code']].assign(
            check=pct.loc[mask,BASE + [row['first'],row['second']]].fillna(.5).mean(axis=1)))
    checked = packed.merge(pd.concat(rebuilt), on=['date','code'], validate='one_to_one')
    assert len(checked) == len(packed)
    np.testing.assert_allclose(checked.score, checked.check, atol=6e-9, rtol=0)
    print(f'2019–2025 年度名单与原交付一致，核对 {len(checked):,} 条综合分。', flush=True)
    whole = summarize(original, tops).sort_values('total', ascending=False)
    scores = [(whole.copy(), '原结果口径')]
    monthly_tables = [original.assign(label='原结果口径')]
    plan_out = plan.copy()
    if repaired_monthly is not None:
        repaired = pd.read_csv(repaired_monthly, usecols=['date','code','open_to_open_return','open_label_exit_date'],
                               parse_dates=['date','open_label_exit_date'])
        fixed = frame.merge(repaired, on=['date','code'], validate='one_to_one', sort=False)
        fixed_monthly, fixed_top = monthly(fixed, list(CARDS), 'open_to_open_return', 'open_label_exit_date')
        fixed_plan, _ = rolling(fixed, factors, fixed_monthly, fixed_top, 'open_label_exit_date', 'open_to_open_return')
        scores.append((summarize(fixed_monthly, fixed_top), '修正版标签敏感性'))
        monthly_tables.append(fixed_monthly.assign(label='修正版标签敏感性'))
        plan_out = plan.join(fixed_plan[['first','score1','second','score2']].add_prefix('repaired_'))
    for table, kind in scores:
        table.insert(0,'name',[CARDS[k][0] for k in table.index])
        table.insert(0,'label',kind)
    save(pd.concat([table for table, _ in scores]), output/'单因子评分总表.csv', index=True)
    plan_out['status'] = ['2018 延伸口径'] + ['11月30日正式交付'] * 7
    plan_out['weight_each'] = .25
    save(plan_out, output/'年度入选因子表.csv', index=True)
    all_years = pd.concat(points_by_year, names=['year','factor']).reset_index()
    save(all_years, output/'历年滚动评分明细.csv')
    save(pd.concat(monthly_tables),
         output/'月度RankIC与五分组收益.csv')
    card_write(output/'因子说明卡.md', plan)
    valid_frame = frame.loc[frame.exit_open_date.le('2025-12-31') & frame.ret_o2o.notna()]
    monthly_corr = [sub[list(CARDS)].rank().corr(min_periods=50).to_numpy()
                    for _, sub in valid_frame.groupby('date')]
    corr = pd.DataFrame(np.nanmean(monthly_corr, axis=0), index=list(CARDS), columns=list(CARDS))
    save(corr, output/'因子秩相关矩阵.csv', index=True)
    make_charts(output, whole, plan, all_years, original, corr)
    print(f'完成。输出 {output}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--factors', type=Path, default=WORK / 'factors')
    parser.add_argument('--backtest', type=Path, default=WORK / 'out_trio')
    parser.add_argument('--repaired-monthly', type=Path, help='Repaired Shanghai labels for the sensitivity check')
    parser.add_argument('--output', type=Path, default=WORK / 'factor_materials')
    args = parser.parse_args()
    run(args.factors, args.backtest, args.repaired_monthly, args.output)

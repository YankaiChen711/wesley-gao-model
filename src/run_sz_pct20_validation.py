"""Apply the frozen Shanghai percentile Top-2 strategy to Shenzhen v12."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from engine.shenzhen_backtest import run as execute
from repro_paths import CONFIG, REPO, WORK

sys.path.insert(0, str(Path(__file__).resolve().parent / 'factor_code'))

from alpha101_operators import correlation, safe_divide, ts_std
from screen_protocol import factor_inputs, preprocess
from verified_factors import CANDIDATES


DEFAULT_DATA = REPO / 'data' / 'sz_validation'
DEFAULT_OUT = WORK / 'sz_validation'
PREFIXES = ('000', '001', '002', '003')
BASE = ['VAL_BP', 'SIZE_MV']
EXEC = ['open', 'adj_open', 'adj_close', 'volume', 'suspended']
LAST = pd.Timestamp('2025-12-31')
FROZEN = {2020: ['LIQ_TURN', 'Alpha055'], 2021: ['Alpha016', 'Alpha055'],
          2022: ['VOL_IVOL', 'LIQ_TURN'], 2023: ['VOL_IVOL', 'LIQ_TURN'],
          2024: ['VOL_IVOL', 'VOL_STD60'], 2025: ['Alpha040', 'VOL_IVOL']}


def read_plan():
    cfg = json.loads((CONFIG / 'top2_execution.json').read_text(encoding='utf-8'))
    plan_path = REPO / 'results/backtest/factor_plan_2019_2025.csv'
    plan = pd.read_csv(plan_path).set_index('validate_year').loc[list(FROZEN)]
    picks = {year: [part.split('(')[0] for part in text.split(' > ')] for year, text in plan.raw_top2.items()}
    assert picks == FROZEN and plan.months.eq(34).all()
    assert (cfg['initial_cash'], cfg['portfolio_size'], cfg['slippage'], cfg['commission_rate']) == (1e6, 20, 0, .0003)
    return cfg, picks


def verified_inputs(data):
    manifest = json.loads((CONFIG / 'sz_input_sha256.json').read_text(encoding='utf-8'))
    actual = {}
    for file, expected in manifest.items():
        with (data / file).open('rb') as handle:
            checksum = file_digest(handle, 'sha256').hexdigest()
        if checksum != expected:
            raise ValueError(f'深市输入文件 SHA-256 不符：{file}')
        actual[file] = checksum
    return actual


def get_scores(daily, sample, calendar, index, signals, picks):
    dates = sample.index.get_level_values('date')
    pos = sample.index
    history = factor_inputs(daily, calendar, signals.index.max(), prefixes=PREFIXES)
    raw = pd.DataFrame(index=pos)
    for number in (16, 40, 55):
        name = f'Alpha{number:03d}'
        raw[name] = CANDIDATES[number](history).reindex(pos)
        print(f'Calculated {name}', flush=True)
    returns = history['returns']
    market = index.close.pct_change(fill_method=None)
    aligned = pd.Series(market.reindex(history.index.get_level_values('date')).to_numpy(), index=history.index)
    volatility = ts_std(returns, 60)
    raw['VOL_STD60'] = -volatility.reindex(pos)
    rho = correlation(returns, aligned, 60).clip(-1, 1)
    raw['VOL_IVOL'] = (-volatility * np.sqrt(1 - rho.pow(2))).reindex(pos)
    print('Calculated VOL_STD60 and VOL_IVOL', flush=True)
    market_values = daily.reindex(pos)[['amount','amount_stale','suspended','volume','circ_mv']]
    amount = market_values.amount.where(market_values.suspended.eq(0) & market_values.volume.gt(0)
                                        & market_values.amount_stale.eq(0) & market_values.amount.gt(0))
    divisor = market_values.circ_mv.where(market_values.circ_mv.gt(0)) * 10000
    raw['LIQ_TURN'] = (-np.log(safe_divide(amount, divisor))).where(sample.mv_inconsistent.eq(0))
    raw['VAL_BP'], raw['SIZE_MV'] = 1 / sample.pb, -np.log(sample.market_cap)
    raw = raw.replace([np.inf,-np.inf], np.nan)
    z = raw.groupby(level='date').transform(preprocess, mad_multiplier=3)
    # Use the same serialized numerical precision as the Shanghai factor matrix.
    z = z.map(lambda v: float(format(v, '.10g')), na_action='ignore')
    ranked = z.groupby(level='date').rank(pct=True, method='average')

    scores = []
    coverage = []
    for signal, trade in signals.items():
        cols = BASE + picks[trade.year]
        selected = ranked.loc[dates == signal, cols]
        available = selected.notna().mean()
        coverage.append(dict(signal_date=signal, trade_date=trade, year=trade.year, pool_size=len(selected),
                             first_factor=cols[2], first_coverage=available[cols[2]], second_factor=cols[3],
                             second_coverage=available[cols[3]], both_coverage=selected[cols[2:]].notna().all(axis=1).mean()))
        part = selected.fillna(.5).assign(score=lambda df: df[cols].mean(axis=1)).reset_index()
        scores.append(part[['date','code','score']])
    return pd.concat(scores, ignore_index=True), pd.DataFrame(coverage)


def metrics(model, nav):
    values = np.r_[1., nav.strategy_nav.to_numpy()]
    y = values[1:] / values[:-1] - 1
    sd = y.std(ddof=1)
    return dict(model=model, final_nav=values[-1], cumulative_return=values[-1] - 1,
                annual_return=values[-1] ** (252 / len(y)) - 1, annual_vol=sd * np.sqrt(252),
                sharpe=y.mean() / sd * np.sqrt(252), max_drawdown=(1 - values / np.maximum.accumulate(values)).max(),
                one_way_annual_turnover=nav.one_way_turnover.sum(min_count=1) * 252 / len(y), fees=nav.fees.sum(min_count=1))


def targets_for(sample, scores, signals):
    base = sample.reset_index()
    base['baseline'] = base.groupby('date')[['pb','market_cap']].rank(ascending=False, method='average').sum(axis=1)
    base = base.merge(scores, on=['date','code'], validate='one_to_one')
    assert len(base) == len(sample) == len(scores)
    base['trade_date'] = base.date.map(signals)
    result = {}
    for model, field in [('深市课程基准','baseline'), ('深市百分位Top2','score')]:
        top = base.sort_values(['date',field,'code'],ascending=[True,False,True]).copy()
        top['rank'] = top.groupby('date').cumcount() + 1
        cap = top.loc[top.ok_tradable_next.eq(1)].groupby('date').nth(19).set_index('date')['rank']
        assert cap.reindex(signals.index).notna().all()
        result[model] = top.loc[top['rank'].le(top.date.map(cap))]
    return result


def check_accounts(days, nav, orders, holdings, selected, term, targets, panel, config):
    signed = orders.fill_value.where(orders.side.eq('sell'), -orders.fill_value) - orders.fees
    balance = config['initial_cash'] + signed.groupby(orders.date).sum().reindex(days,fill_value=0).cumsum()
    marks = holdings.groupby('date').market_value.sum().reindex(days,fill_value=0)
    np.testing.assert_allclose(balance,nav.cash,atol=1e-5,rtol=0)
    np.testing.assert_allclose(balance + marks,nav.equity,atol=1e-5,rtol=0)
    np.testing.assert_allclose(orders.groupby('date').fees.sum().reindex(days,fill_value=0),nav.fees,atol=1e-8)
    fills = orders.loc[orders.fill_value.gt(0)]
    reference = panel.reindex(pd.MultiIndex.from_arrays([fills.code,fills.signal_date],names=panel.index.names))
    assert np.where(fills.side.eq('buy'), reference.ok_tradable_next.eq(1),reference.ok_sellable_next.eq(1)).all()
    assert selected.groupby('date').size().eq(20).all() and selected.date.nunique() == targets.date.nunique()
    assert np.isclose(term.prior_mark_value.sum(),nav.delisting_write_down.sum())


def save(frame, out, name):
    frame.to_csv(out / name, index=False, encoding='utf-8-sig')


def run(data, out):
    out.mkdir(parents=True,exist_ok=True)
    hashes = verified_inputs(data)
    config, picks = read_plan()
    panel = pd.read_csv(data/'sz/monthly.csv',parse_dates=['date','next_open_date'],low_memory=False).set_index(['code','date']).sort_index()
    dates = panel.index.get_level_values('date')
    codes = panel.index.get_level_values('code')
    good = panel.pool_ok.eq(1) & panel.pb.gt(0) & np.isfinite(panel.pb) & panel.market_cap.gt(0) & np.isfinite(panel.market_cap)
    assert panel.index.is_unique and good.sum() == 96168 and codes[good].str.startswith(PREFIXES).all()
    calendar = pd.DatetimeIndex(pd.read_csv(data/'源表/trade_calendar_full.csv',parse_dates=['date']).date)
    index = pd.read_csv(data/'源表/csi300_daily.csv',parse_dates=['date']).set_index('date')
    month_to_trade = pd.Series(calendar[1:],index=calendar[:-1]).reindex(dates[good].unique().sort_values())
    signals = month_to_trade.loc[month_to_trade.le(LAST) & month_to_trade.dt.year.isin(picks)]
    days = calendar[(calendar >= signals.iloc[0]) & (calendar <= LAST)]
    assert len(signals) == 70 and signals.iloc[0] == pd.Timestamp('2020-03-02')
    sample = panel.loc[good & dates.isin(signals.index)]
    daily = pd.read_pickle(data/'sz/daily.pkl')
    assert daily.index.is_unique
    cache_file = out/'固定沪市组合_深市月末打分.csv'
    manifest_file = out/'运行口径.json'
    prior = dict(input_sha256=hashes, first_signal=str(signals.index.min().date()), start=str(days.min().date()),
                 end=str(days.max().date()), rebalances=len(signals), picks={str(y): p for y, p in picks.items()})
    if cache_file.exists() and manifest_file.exists() and json.loads(manifest_file.read_text(encoding='utf-8')) == prior:
        scores = pd.read_csv(cache_file,parse_dates=['date'],float_precision='round_trip')
    else:
        scores, coverage = get_scores(daily,sample,calendar,index,signals,picks)
        save(scores,out,cache_file.name)
        save(coverage,out,'逐月股票池与因子覆盖.csv')
        manifest_file.write_text(json.dumps(prior,ensure_ascii=False,indent=2),encoding='utf-8')
    targets = targets_for(sample,scores,signals)
    histories = daily.loc[daily.index.get_level_values('code').isin(set().union(*(set(frame.code) for frame in targets.values()))), EXEC]
    del daily
    events = pd.read_csv(data/'事件清单.csv',parse_dates=['last_date']).query("市场 == 'SZ'")
    events = events.loc[events.code.str.startswith(PREFIXES)].set_index('code')
    assert events.index.is_unique
    candidate = events.loc[events['类别'].eq('交易终止') & events.delist_date.notna() & events.delist_source.eq('深交所·终止上市日期')]
    config['delisting'] = {code:dict(date=row.delist_date,source=row.delist_source) for code,row in candidate.iterrows()}
    verified_events = pd.read_csv(CONFIG / 'sz_verified_delistings.csv')
    assert verified_events.code.is_unique
    config['delisting'].update({row.code:dict(date=row.delist_date,source=row.source) for row in verified_events.itertuples()})
    tables, summary = [], []
    for model, selected in targets.items():
        print(f'Executing {model}',flush=True)
        nav, orders, holdings, term, chosen, skipped = execute(days,histories,panel.reset_index(),selected,index,events,config)
        check_accounts(days,nav,orders,holdings,chosen,term,selected,panel,config)
        summary.append(metrics(model,nav) | {'replacements':int(chosen['rank'].gt(20).sum()), 'delistings':len(term)})
        tables.append((model,nav,orders,term,chosen))
        for decision in term.itertuples():
            print('Held delisting:',model,decision.code,decision.date.date(),round(decision.prior_mark_value,2),decision.source,flush=True)
    index_nav = nav.assign(strategy_nav=nav.csi300_nav,one_way_turnover=np.nan,fees=np.nan)
    summary.append(metrics('沪深300价格指数',index_nav))
    all_ends = [(model, n.groupby(n.date.dt.year).strategy_nav.last()) for model,n,*_ in tables]
    all_ends.append(('沪深300价格指数',index_nav.groupby(index_nav.date.dt.year).strategy_nav.last()))
    annual = pd.DataFrame({model: end/end.shift(fill_value=1.)-1 for model,end in all_ends}).reset_index(names='year')
    combined_term = pd.concat([term.assign(model=model) for model,_,_,term,_ in tables],ignore_index=True)
    needs_review = combined_term.loc[~combined_term.code.isin(verified_events.code),['code','date','source']].drop_duplicates()
    if not needs_review.empty:
        save(needs_review,out,'实际持仓待核实摘牌.csv')
        print(needs_review.to_string(index=False),flush=True)
        raise ValueError('核实上列实际持仓的摘牌公告后，再生成正式绩效。')
    for model,n,orders,term,chosen in tables:
        save(n,out,f'{model}_日净值.csv')
        save(orders,out,f'{model}_成交明细.csv')
        save(chosen,out,f'{model}_逐月持仓.csv')
    save(combined_term,out,'持仓摘牌明细.csv')
    save(pd.DataFrame(summary),out,'深市回测绩效.csv')
    save(annual,out,'深市分年收益.csv')
    save(pd.DataFrame({'year':list(picks),'factor_1':[x[0] for x in picks.values()],
                       'factor_2':[x[1] for x in picks.values()],'weight_each':.25}),out,'固定沪市年度因子.csv')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(annual.to_string(index=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    arguments = parser.parse_args()
    run(arguments.data, arguments.out)

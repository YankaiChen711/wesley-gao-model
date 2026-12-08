"""Reproduce the finalized Shanghai Top2 book and its risk and return attribution."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine.backtest import run as execute
from engine.baseline import execution_candidates, rank_candidates
from repro_paths import CONFIG, DATA, REPO, WORK
from top2_risk_charts import make_charts


START = pd.Timestamp('2019-01-02')
END = pd.Timestamp('2025-12-31')
BASE = ['VAL_BP', 'SIZE_MV']
COMPONENTS = ['intercept','VAL_BP','SIZE_MV','Top1','Top2','stock_residual',
              'out_of_pool','fees','delisting']
DAILY_SHA = '65ed790d672e19c758a3f36370aab7707222ad877a9e491abdf150868020c29e'


def from_nav(nav, initial=1.):
    return nav / nav.shift(fill_value=initial) - 1.


def drawdown(nav):
    return nav / nav.cummax().clip(lower=1.) - 1.


def episodes(series):
    current_peak = series.index[0]
    peak_value = max(1., series.iloc[0])
    trough = current_peak
    periods = []
    for date, value in series.items():
        if value >= peak_value:
            if trough > current_peak:
                periods.append((current_peak, trough, date, series.loc[trough]/peak_value-1))
            current_peak, trough, peak_value = date, date, value
        elif trough == current_peak or value < series.loc[trough]:
            trough = date
    if trough > current_peak:
        periods.append((current_peak, trough, pd.NaT, series.loc[trough]/peak_value-1))
    result = pd.DataFrame(periods,columns=['peak','trough','recovery','drawdown'])
    trading_dates = pd.Series(range(len(series)),index=series.index)
    result['days_to_trough'] = result.trough.map(trading_dates)-result.peak.map(trading_dates)
    result['days_to_recovery'] = result.recovery.map(trading_dates)-result.peak.map(trading_dates)
    return result.sort_values('drawdown')


def return_stats(nav, ret):
    monthly_nav = nav.resample('ME').last()
    month = from_nav(monthly_nav)
    yearly = from_nav(nav.resample('YE').last())
    metrics = []
    for name in nav:
        r, bm = ret[name], ret['沪深300价格指数']
        dd = drawdown(nav[name])
        excess = r-bm
        q = r.quantile(.05)
        metrics.append(dict(model=name, end_nav=nav[name].iloc[-1], cumulative=nav[name].iloc[-1]-1,
                            annual=nav[name].iloc[-1]**(252/len(r))-1, volatility=r.std()*np.sqrt(252),
                            sharpe=r.mean()/r.std()*np.sqrt(252), max_drawdown=-dd.min(),
                            worst_day=r.min(), worst_month=month[name].min(),
                            positive_months=int(month[name].gt(0).sum()), monthly_win=month[name].gt(0).mean(),
                            var95=-q, es95=-r.loc[r.le(q)].mean(), beta=r.cov(bm)/bm.var(), correlation=r.corr(bm),
                            tracking_error=excess.std()*np.sqrt(252), number_of_months=len(month)))
    return pd.DataFrame(metrics).set_index('model'), month, yearly


def opening_values(book, previous, daily, date):
    q = daily.reindex(pd.MultiIndex.from_arrays(
        [book.index, np.repeat(date,len(book))], names=['code','date'])).droplevel('date')
    usable = q.suspended.eq(0) & q.volume.gt(0) & np.isfinite(q.adj_open) & q.adj_open.gt(0)
    quote = q.adj_open.where(usable, previous.reindex(book.index))
    return quote * book


def attributions(positions, orders, terminal, chosen, daily, nav, matrix, labels, plans, panel):
    # Daily position units change only at rebalances or at a verified delisting.
    held = {day: g.set_index('code') for day,g in positions.groupby('date')}
    opening = orders.groupby('date').pretrade_nav.first()
    fees = orders.groupby('date').fees.sum()
    targets = chosen.groupby('trade_date').date.first()
    lookup = {day: g.reset_index('date',drop=True) for day,g in matrix.groupby(level='date')}
    metadata = panel.set_index(['date','code'])
    exposure_rows, rows, sector_rows, position_rows = [], [], [], []
    days = pd.Index(nav.index)
    for i, (date, capital) in enumerate(opening.items()):
        signal = targets.at[date]
        end = opening.index[i+1] if i+1 < len(opening) else nav.index[-1]
        final = end == END
        book = held[date].adjusted_units
        pos = days.get_loc(date)
        last = held[days[pos-1]].adjusted_mark if pos else pd.Series(dtype='float64')
        start_mv = opening_values(book,last,daily,date)
        cash = nav.at[date,'cash']
        posttrade_nav = start_mv.sum() + cash
        assert np.isclose(posttrade_nav+fees[date],capital,rtol=1e-12)
        risk_weight = start_mv/posttrade_nav
        if final:
            end_mv = held[end].market_value.reindex(book.index)
        else:
            last = held[days[days.get_loc(end)-1]].adjusted_mark
            end_mv = opening_values(book,last,daily,end)

        exiting = terminal.loc[terminal.date.gt(date) & terminal.date.le(end)].set_index('code')
        if not exiting.empty:
            end_mv.loc[exiting.index] = exiting.prior_mark_value
        assert end_mv.notna().all()
        stock_pnl = (end_mv-start_mv)/capital
        exit_equity = nav.at[end,'equity'] if final else opening.at[end]
        observed = exit_equity / capital - 1
        expense = -fees[date]/capital
        delisting = -exiting.prior_mark_value.sum()/capital
        np.testing.assert_allclose(stock_pnl.sum()+expense+delisting,observed,atol=2e-12,rtol=0)

        factors = BASE + plans[date.year]
        observed_percentiles = lookup[signal][factors]
        profile = observed_percentiles.fillna(.5)-.5
        if final:
            rows_open = daily.xs(date,level='date').reindex(profile.index)
            rows_close = daily.xs(end,level='date').reindex(profile.index)
            valid_open = rows_open.suspended.eq(0) & rows_open.volume.gt(0) & rows_open.adj_open.gt(0)
            valid_close = rows_close.suspended.eq(0) & rows_close.volume.gt(0) & rows_close.adj_close.gt(0)
            y = rows_close.adj_close.where(valid_close)/rows_open.adj_open.where(valid_open)-1
        else:
            lab = labels.loc[signal].reindex(profile.index)
            usable = lab.open_label_valid.eq(1) & lab.open_label_entry_date.eq(date) & lab.open_label_exit_date.eq(end)
            y = lab.open_to_open_return.where(usable)
        y = y.where(np.isfinite(y)).dropna()
        x = np.column_stack([np.ones(len(y)),profile.loc[y.index]])
        coeff,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
        assert len(y) >= 500 and rank == 5
        fit = x@coeff
        r2 = 1-np.square(y-fit).sum()/np.square(y-y.mean()).sum()
        weight = start_mv/capital
        covered = weight.index.intersection(profile.index)
        missing_weights = observed_percentiles.loc[covered].isna().mul(weight.loc[covered],axis=0).sum()
        portfolio_exposure = profile.loc[covered].mul(weight.loc[covered],axis=0).sum()
        prediction = np.r_[weight.loc[covered].sum(),portfolio_exposure.to_numpy()]*coeff
        residual = stock_pnl.loc[covered].sum()-prediction.sum()
        outside = stock_pnl.loc[~stock_pnl.index.isin(covered)].sum()
        items = [*prediction,residual,outside,expense,delisting]
        np.testing.assert_allclose(sum(items),observed,atol=2e-12,rtol=0)
        rows.append(dict(date=date, signal=signal, end=end, end_mark='close' if final else 'open',
                         stocks_fit=len(y), r2=r2, condition=np.linalg.cond(x), actual=observed,
                         reconciliation_error=sum(items)-observed,
                         coverage=weight.loc[covered].sum(), first=factors[2], second=factors[3],
                         modeled_holdings=len(covered), outside_weight=weight.sum()-weight.loc[covered].sum(),
                         missing_bp_weight=missing_weights.iloc[0], missing_size_weight=missing_weights.iloc[1],
                         missing_top1_weight=missing_weights.iloc[2], missing_top2_weight=missing_weights.iloc[3],
                         **dict(zip(['beta_intercept','beta_bp','beta_size','beta_top1','beta_top2'],coeff)),
                         **dict(zip(COMPONENTS,items))))
        position_rows.append(pd.DataFrame({'date':date,'signal':signal,'code':book.index,
                                          'units':book.to_numpy(),'open_value':start_mv.to_numpy(),
                                          'weight_pretrade_nav':weight.to_numpy(),
                                          'weight_posttrade_nav':risk_weight.to_numpy(),
                                          'in_signal_pool':book.index.isin(profile.index),
                                          'stock_contribution_before_delisting':stock_pnl.to_numpy()}))
        snapshot = metadata.loc[signal]
        industries = snapshot.industry_asof.reindex(book.index).fillna('行业未识别')
        sector_weights = risk_weight.groupby(industries).sum()
        for name, share in sector_weights.items():
            sector_rows.append(dict(date=date,industry=name,weight=share))
        market_cap_percentile = snapshot.market_cap.reindex(profile.index).rank(pct=True).reindex(book.index)
        known = float(risk_weight.loc[market_cap_percentile.notna()].sum())
        stock_hhi = ((start_mv/start_mv.sum())**2).sum()
        exposure_rows.append(dict(date=date, active_names=len(book), model_weight=risk_weight.sum(), hhi=stock_hhi,
                                  cap_data_weight=known, weighted_cap_pct=float((market_cap_percentile*risk_weight).sum()/known),
                                  small_quintile_weight=risk_weight.loc[market_cap_percentile.le(.2)].sum(),
                                  top_sector=sector_weights.drop('行业未识别',errors='ignore').max(),
                                  unknown_industry=sector_weights.get('行业未识别',0.),
                                  value_exposure=portfolio_exposure.iloc[0], size_exposure=portfolio_exposure.iloc[1],
                                  top1_exposure=portfolio_exposure.iloc[2], top2_exposure=portfolio_exposure.iloc[3]))
    return pd.DataFrame(rows), pd.DataFrame(exposure_rows), pd.DataFrame(sector_rows), pd.concat(position_rows)


def run(source, repaired, output):
    if not repaired.is_file():
        raise FileNotFoundError(f'需要修正版沪市月表用于收益归因：{repaired}')
    output.mkdir(parents=True, exist_ok=True)
    expected = REPO / 'results/backtest'
    reference = pd.read_csv(expected/'nav_model_pct20.csv', parse_dates=['date']).set_index('date')
    baseline = pd.read_csv(expected/'nav_fixedrank.csv', parse_dates=['date']).set_index('date')
    config = json.loads((CONFIG/'top2_execution.json').read_text(encoding='utf-8'))
    scores = pd.read_csv(WORK/'out_trio/scores_P_pct_top2.csv', parse_dates=['date'])
    plan = pd.read_csv(WORK/'out_trio/plan_trio.csv')
    old_months = pd.read_csv(expected/'monthly_2019_2025.csv', parse_dates=['date'])
    plans = dict(zip(plan.validate_year,plan.raw_top2.map(lambda x: [p.split('(')[0] for p in x.split(' > ')])))
    factor_values = pd.read_csv(WORK/'factors/factor_matrix_z.csv', parse_dates=['date']).set_index(['date','code'])
    matrix = factor_values.groupby(level='date').rank(pct=True)
    score_check = scores.set_index(['date','code']).join(matrix,how='left',validate='one_to_one')
    years = score_check.index.get_level_values('date').year + (score_check.index.get_level_values('date').month==12)
    for y,picks in plans.items():
        check = score_check.loc[years==y]
        np.testing.assert_allclose(check[BASE+picks].fillna(.5).mean(axis=1),check.score,atol=6e-9,rtol=0)
    matrix = matrix.swaplevel().sort_index()
    cols = ['code','date','pb','market_cap','pool_ok','next_open_date','next_open_px','next_open_tradable',
            'next_open_limit_up','next_open_limit_down','ok_tradable_next','ok_sellable_next','industry_asof']
    panel = pd.read_csv(source/'sh/monthly.csv',usecols=cols,parse_dates=['date','next_open_date'])
    raw_events = pd.read_csv(source/'事件清单.csv',parse_dates=['last_date']).query("市场=='SH'").set_index('code')
    verified = config['delisting']
    config['delisting'] = {code:verified.get(code,dict(date=row.delist_date,source=row.delist_source))
                          for code,row in raw_events.loc[raw_events['类别'].eq('交易终止')].iterrows()
                          if code in verified or pd.notna(row.delist_date)}
    calendar = pd.DatetimeIndex(pd.read_csv(source/'源表/trade_calendar_full.csv',parse_dates=['date']).date)
    index = pd.read_csv(source/'源表/csi300_daily.csv',parse_dates=['date']).set_index('date')
    days = calendar[(calendar>=START)&(calendar<=END)]
    signals = pd.Series(calendar[1:],index=calendar[:-1]).reindex(pd.DatetimeIndex(sorted(panel.date.unique())))
    signals = signals.loc[signals.between(START,END)]
    assert len(signals)==84
    ranked = rank_candidates(panel,signals,scores)
    targets = execution_candidates(ranked,20,signals)
    daily_path = source/'sh/daily.pkl'
    with daily_path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=DAILY_SHA:
            raise ValueError('日行情与已核验的原 v12 数据版本不一致。')
    daily = pd.read_pickle(daily_path)[['open','adj_open','adj_close','suspended','volume']]
    daily = daily.loc[(daily.index.get_level_values('date')>=START) &
                      (daily.index.get_level_values('date')<=END)]
    held_quotes = daily.loc[daily.index.get_level_values('code').isin(targets.code.unique())]
    replay,orders,positions,terminal,chosen,_=execute(days,held_quotes,panel,targets,index,raw_events,config)
    replay = replay.set_index('date')
    pd.testing.assert_frame_equal(replay, reference, check_exact=False, rtol=1e-9, atol=1e-7)
    assert len(chosen)==1680 and terminal.code.isin(verified).all()
    print('正式逐日净值核对通过',len(replay),'交易日；开始持仓归因。',flush=True)
    slip, *_ = execute(days,held_quotes,panel,targets,index,raw_events,dict(config,slippage=.0005))
    cost_test = {0.: replay.strategy_nav.iloc[-1], .0005:slip.strategy_nav.iloc[-1]}
    cost_test = pd.DataFrame([dict(slippage=k,end_nav=v,annual=v**(252/len(days))-1) for k,v in cost_test.items()])
    labs = pd.read_csv(repaired, usecols=['date','code','open_to_open_return','open_label_valid',
                        'open_label_entry_date','open_label_exit_date'],
                        parse_dates=['date','open_label_entry_date','open_label_exit_date']).set_index(['date','code'])
    attribution, exposure, industries, opening_positions = attributions(
        positions,orders,terminal,chosen,daily,replay,matrix,labs,plans,panel)
    linked = attribution[COMPONENTS].mul((1+attribution.actual).cumprod().shift(fill_value=1),axis=0)
    np.testing.assert_allclose(linked.sum().sum(),replay.strategy_nav.iloc[-1]-1,atol=1e-10,rtol=0)
    attribution['year'] = attribution.date.dt.year
    linked = linked.assign(year=attribution.year,date=attribution.date)
    year_total = attribution.groupby('year')[['actual',*COMPONENTS]].sum()
    within_year = attribution.groupby('year').actual.transform(
        lambda values:(1+values).cumprod().shift(fill_value=1))
    year_linked = attribution[COMPONENTS].mul(within_year,axis=0).groupby(attribution.year).sum()
    year_linked['actual'] = (1+attribution.actual).groupby(attribution.year).prod()-1
    np.testing.assert_allclose(year_linked[COMPONENTS].sum(axis=1),year_linked.actual,atol=1e-10,rtol=0)

    nav = pd.DataFrame({'百分位 Top2':replay.strategy_nav,'课程固定排名基准':baseline.strategy_nav,
                        '沪深300价格指数':replay.csi300_nav})
    ret = from_nav(nav)
    metrics, months, years = return_stats(nav,ret)
    prior = old_months.set_index('date').pct20
    np.testing.assert_allclose(months['百分位 Top2'].reindex(prior.index),prior,atol=1e-10)
    assert len(months)==84 and len(prior)==83 and pd.Timestamp('2019-01-31') not in prior.index
    rolling_risk = ret.rolling(63).std().mul(np.sqrt(252)).add_prefix('vol_')
    rolling_risk['beta252'] = ret.iloc[:,0].rolling(252).cov(ret.iloc[:,2])/ret.iloc[:,2].rolling(252).var()
    rolling_risk['te252'] = (ret.iloc[:,0]-ret.iloc[:,2]).rolling(252).std()*np.sqrt(252)
    drawdowns = nav.apply(drawdown)
    periods = pd.concat([episodes(nav[c]).head(5).assign(model=c) for c in nav],ignore_index=True)
    stress = months.nsmallest(6,'沪深300价格指数')
    costs = replay[['fees','delisting_write_down','one_way_turnover']].resample('YE').sum()
    for file, frame, keep_index in [
        ('风险指标',metrics,True),('月收益_84期',months,True),('年收益',years,True),
        ('回撤区间',periods,False),('市场压力月',stress,True),('滚动风险',rolling_risk,True),
        ('因子归因_逐月',attribution,False),('因子归因_年度加总',year_total,True),
        ('因子归因_年度复利汇总',year_linked,True),('归因使用的开盘持仓',opening_positions,False),
        ('因子归因_复利链接贡献',linked,False),('持仓集中度与风格',exposure,False),
        ('期初行业暴露',industries,False),('年度费用换手与减记',costs,True),('滑点敏感性',cost_test,False),
        ('摘牌事件',terminal,False),('日净值与回撤',nav.join(drawdowns.add_prefix('drawdown_')),True),
    ]:
        frame.to_csv(output/(file+'.csv'),index=keep_index,encoding='utf-8-sig',float_format='%.10f')
    ledger = output / '回测对账'
    ledger.mkdir(exist_ok=True)
    for file, frame, keep_index in [('holdings',positions,False),('orders',orders,False),
                                    ('selections',chosen,False),('cash_fees_nav',replay,True)]:
        frame.to_csv(ledger/(file+'.csv'),index=keep_index,encoding='utf-8-sig',float_format='%.12f')
    make_charts(output,nav,drawdowns,rolling_risk,periods,stress,exposure,attribution,linked,cost_test)
    print(metrics.round(6).to_string(),flush=True)
    print('Top2 compounded attribution:',linked[COMPONENTS].sum().round(5).to_dict(),flush=True)
    print('Monthly coverage, regress R2:',attribution.coverage.mean(), attribution.r2.median(),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DATA)
    parser.add_argument('--repaired', type=Path, default=REPO / 'data/v12_repaired/sh/monthly.csv')
    parser.add_argument('--output', type=Path, default=WORK / 'risk')
    run(**vars(parser.parse_args()))

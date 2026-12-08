"""Recompute the product-fee scenarios, fund comparison and capacity stress table."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from repro_paths import DATA, REPO, WORK

FUNDS = {
    '001917': '001917_招商量化精选股票发起式 A',
    '001980': '001980_中欧量化驱动混合 A',
    '000172': '000172_华泰柏瑞量化增强混合 A',
}


def fee_nav(returns, management, performance):
    year_ends = set(returns.groupby(returns.index.year).tail(1).index)
    nav = high_water_mark = 1.0
    values = []
    for date, value in returns.items():
        if pd.notna(value):
            nav *= (1 + value) * (1 - management / 252)
            if date in year_ends:
                nav -= performance * max(0, nav - high_water_mark)
                high_water_mark = max(high_water_mark, nav)
        values.append(nav)
    return pd.Series(values, index=returns.index)


def capacity(orders_file, output):
    orders = pd.read_csv(orders_file, parse_dates=['date', 'signal_date'])
    trades = orders.loc[orders.fill_value.gt(0)].copy()
    trades['share_of_capital'] = trades.fill_value / trades.pretrade_nav
    trades = trades.groupby(['date', 'signal_date', 'code'], as_index=False).share_of_capital.sum()
    panel = pd.read_csv(DATA/'sh/monthly.csv', usecols=['date', 'code', 'amount_20d'], parse_dates=['date'])
    panel = panel.rename(columns={'date': 'signal_date'})
    trades = trades.merge(panel, on=['signal_date', 'code'], how='left', validate='many_to_one')
    valid = trades.amount_20d.gt(0) & np.isfinite(trades.amount_20d)
    peak_per_yuan = (trades.loc[valid, 'share_of_capital'] / trades.loc[valid, 'amount_20d']).groupby(trades.date).max()
    records = []
    for capital in (5_000_000, 10_000_000, 20_000_000, 43_000_000):
        peak = capital * peak_per_yuan
        records.append(dict(capital=capital, median_peak=peak.median(), months=peak.size,
                            above_10_percent=peak.gt(.1).sum(), halved_adv_above_10_percent=peak.gt(.05).sum()))
    pd.DataFrame(records).to_csv(output/'容量压力测试.csv', index=False, encoding='utf-8-sig')
    thresholds = .1 / peak_per_yuan
    print(f'容量：{int(valid.sum())}/{len(trades)} 个成交股票日有成交额；'
          f'中位数 {thresholds.median():,.0f} 元，P10 {thresholds.quantile(.1):,.0f} 元。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', action='store_true', help='Use the included strategy NAV snapshot.')
    parser.add_argument('--orders', type=Path, help='Override the input order ledger for capacity stress.')
    args = parser.parse_args()
    output = WORK / ('reference_product' if args.reference else 'product')
    output.mkdir(parents=True, exist_ok=True)
    nav_file = (REPO/'results/backtest/nav_model_pct20.csv' if args.reference
                else WORK/'out_trio/nav_P_pct_top2.csv')
    strategy = pd.read_csv(nav_file, parse_dates=['date']).set_index('date').strategy_nav
    returns = strategy / strategy.shift(fill_value=1) - 1
    scenarios = []
    for management, performance in ((0., 0.), (.01, 0.), (.01, .20), (.015, .20)):
        nav = fee_nav(returns, management, performance)
        scenarios.append(dict(management=management, performance=performance, end_nav=nav.iloc[-1],
                              annualized=nav.iloc[-1]**(252/len(nav))-1))
    pd.DataFrame(scenarios).to_csv(output/'产品费率情景.csv', index=False, encoding='utf-8-sig')
    after_fees = fee_nav(strategy.pct_change(), .01, .20)
    aligned = after_fees.to_frame('韦斯利高模型（20 只，扣产品费后）')
    for code, name in FUNDS.items():
        quotes = pd.read_csv(REPO / 'data/funds' / f'{code}.csv', parse_dates=['净值日期']).set_index('净值日期')
        growth = (1 + quotes.sort_index()['日增长率_pct'] / 100).cumprod()
        aligned[name] = growth.reindex(aligned.index) / growth.loc[aligned.index[0]]
    assert aligned.notna().all().all()
    aligned.to_csv(output/'统一交易日净值_扣产品费后_2019–2025.csv', encoding='utf-8-sig', index_label='日期')
    if not args.reference or args.orders is not None:
        capacity(args.orders or WORK/'out_trio/orders_top2.csv', output)


if __name__ == '__main__':
    main()

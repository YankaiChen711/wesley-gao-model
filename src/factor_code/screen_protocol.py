"""Shanghai development-period single-factor screen for protocol 05."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from protocol_factors import CANDIDATES


MAIN_PREFIXES = ('600', '601', '603', '605')
PRICE_FIELDS = ['adj_open', 'adj_high', 'adj_low', 'adj_close', 'adj_vwap']
INPUT_FIELDS = PRICE_FIELDS + ['volume', 'returns', 'suspended', 'amount_stale', 'adj_inconsistent']
POOL_FIELDS = ['code', 'date', 'pool_ok', 'pb', 'market_cap']


def schedule_observations(calendar, first_signal, known_through):
    """Use adjacent market-wide executions, even when a stock disappears."""
    end_of_month = pd.Series(calendar, index=calendar.to_period('M')).groupby(level=0).last()
    next_by_day = pd.Series(calendar[1:], index=calendar[:-1])
    entries = end_of_month.map(next_by_day)
    schedule = pd.DataFrame({'entry_date': entries, 'exit_date': entries.shift(-1)})
    schedule.index = pd.DatetimeIndex(end_of_month.to_numpy(), name='date')
    return schedule.loc[(schedule.index >= first_signal) & schedule.exit_date.le(known_through)]


def screen_pool(monthly, schedule):
    selected = monthly.loc[monthly.date.isin(schedule.index) & monthly.code.str.startswith(MAIN_PREFIXES)]
    if selected.duplicated(['code', 'date']).any():
        raise ValueError('沪市月表存在重复证券日期')
    eligible = selected.pool_ok.eq(1) & np.isfinite(selected.pb) & selected.pb.gt(0)
    eligible &= np.isfinite(selected.market_cap) & selected.market_cap.gt(0)
    pool = selected.loc[eligible].join(schedule, on='date').set_index(['code', 'date']).sort_index()
    if pool.empty:
        raise ValueError('指定区间内没有符合协议的股票月记录')
    return pool


def opening_labels(daily, pool):
    prices = []
    codes = pool.index.get_level_values('code')
    for column in ('entry_date', 'exit_date'):
        keys = pd.MultiIndex.from_arrays([codes, pool[column]], names=['code', 'date'])
        snapshot = daily.reindex(keys)
        observed = snapshot.suspended.eq(0) & snapshot.volume.gt(0) & snapshot.adj_open.gt(0)
        prices.append(snapshot.adj_open.where(observed & np.isfinite(snapshot.adj_open)).to_numpy())
    return pd.Series(prices[1] / prices[0] - 1, index=pool.index, name='future_return')


def factor_inputs(daily, calendar, last_signal, prefixes=MAIN_PREFIXES):
    dates = daily.index.get_level_values('date')
    codes = daily.index.get_level_values('code')
    data = daily.loc[(dates <= last_signal) & codes.str.startswith(prefixes), INPUT_FIELDS].sort_index().copy()
    if data.empty:
        raise ValueError('没有指定区间和证券代码前缀的日行情')
    keys = data.index.to_frame(index=False)
    positions = calendar.get_indexer(keys.date)
    if (positions < 0).any():
        raise ValueError('日行情含不在交付交易日历上的日期')
    gaps = keys.code.eq(keys.code.shift()).to_numpy()[1:] & (np.diff(positions) != 1)
    if gaps.any():
        raise ValueError('同一股票的日行情跨度内有交易日缺口，请先按市场日历显式补缺失行')
    no_trade = data.suspended.ne(0) | data.volume.le(0) | data.volume.isna()
    data[PRICE_FIELDS] = data[PRICE_FIELDS].where(~no_trade, np.nan).where(lambda x: x.gt(0))
    data['volume'] = data.volume.where(~no_trade)
    data['adj_vwap'] = data.adj_vwap.where(data.amount_stale.eq(0))
    valid_returns = ~no_trade & data.adj_inconsistent.eq(0)
    data['returns'] = data.returns.where(valid_returns)
    return data.replace([np.inf, -np.inf], np.nan)


def preprocess(values, mad_multiplier):
    """Course convention: 3 scaled MAD by default, with raw values if MAD=0."""
    median = values.median()
    mad = (values - median).abs().median()
    if pd.notna(mad) and mad > 0:
        width = mad_multiplier * 1.4826 * mad
        values = values.clip(median - width, median + width)
    std = values.std(ddof=1)
    return (values - values.mean()) / std if pd.notna(std) and std > 0 else values * np.nan


def average_ranks(values):
    return values.rank(method='average')


def corr(left, right):
    if left.nunique() < 2 or right.nunique() < 2:
        return np.nan
    return float(left.corr(right))


def evaluate(values, labels, minimum):
    """Form groups using only signal values, then join realized returns."""
    metrics = []
    dates = values.index.get_level_values('date').unique().sort_values()
    for date in dates:
        signal = values.xs(date, level='date')
        target = labels.xs(date, level='date')
        valid = signal.dropna()
        paired = pd.concat({'factor': valid, 'label': target}, axis=1).dropna()
        row = {'date': date, 'eligible': len(signal), 'factor_valid': len(valid),
               'label_valid': int(target.notna().sum()), 'paired': len(paired),
               'ic': np.nan, 'rank_ic': np.nan, **{f'q{i}': np.nan for i in range(1, 6)},
               **{f'q{i}_paired': 0 for i in range(1, 6)}}
        if len(paired) >= minimum:
            row['ic'] = corr(paired.factor, paired.label)
            row['rank_ic'] = corr(average_ranks(paired.factor), average_ranks(paired.label))
            groups = np.ceil(average_ranks(valid) * 5 / len(valid)).astype(int)
            realized = target.reindex(groups.index).groupby(groups)
            counts = realized.count().reindex(range(1, 6), fill_value=0)
            row.update({f'q{i}_paired': int(counts[i]) for i in range(1, 6)})
            if counts.gt(0).all():
                means = realized.mean()
                row.update({f'q{i}': float(means[i]) for i in range(1, 6)})
        metrics.append(row)
    return pd.DataFrame(metrics).set_index('date').sort_index()


def summarize(periods, direction=None):
    rank_ic = periods.rank_ic.dropna()
    plain_ic = periods.ic.dropna()
    std = rank_ic.std(ddof=1)
    if direction is None:
        direction = int(np.sign(rank_ic.mean())) if len(rank_ic) else 0
    directed = rank_ic * direction if direction else rank_ic
    summary = {
        'signal_months': len(periods), 'rank_ic_months': len(rank_ic),
        'coverage': (periods.factor_valid / periods.eligible).mean(),
        'label_coverage': (periods.label_valid / periods.eligible).mean(),
        'mean_ic': plain_ic.mean(), 'std_ic': plain_ic.std(ddof=1),
        'icir': plain_ic.mean() / plain_ic.std(ddof=1) if plain_ic.std(ddof=1) > 0 else np.nan,
        'ic_positive_rate': plain_ic.gt(0).mean(),
        'mean_rank_ic': rank_ic.mean(), 'std_rank_ic': std,
        'rank_icir': rank_ic.mean() / std if std > 0 else np.nan,
        'rank_ic_positive_rate': rank_ic.gt(0).mean(), 'development_direction': direction,
        'oriented_rank_icir': directed.mean() / std if std > 0 else np.nan,
        'oriented_rank_ic_positive_rate': directed.gt(0).mean(),
    }
    group_cols = [f'q{i}' for i in range(1, 6)]
    complete = periods[group_cols].dropna()
    mean_groups = complete.mean()
    summary['five_group_months'] = len(complete)
    summary.update({f'{col}_mean_return': mean_groups[col] for col in group_cols})
    summary['q5_minus_q1'] = mean_groups.q5 - mean_groups.q1
    summary['oriented_q5_minus_q1'] = summary['q5_minus_q1'] * direction if direction else np.nan
    ranks = pd.Series(range(1, 6), index=group_cols, dtype=float)
    summary['group_monotonicity'] = corr(ranks, average_ranks(mean_groups))
    return summary


def run(data_root, output, first_signal, known_through, minimum=20, mad_multiplier=3.0):
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(data_root / '源表/trade_calendar_full.csv').iloc[:, 0])).sort_values()
    if calendar.isna().any() or calendar.has_duplicates:
        raise ValueError('交易日历存在缺失或重复日期')
    schedule = schedule_observations(calendar, first_signal, known_through)
    monthly = pd.read_csv(data_root / 'sh/monthly.csv', usecols=POOL_FIELDS, parse_dates=['date'])
    pool = screen_pool(monthly, schedule)
    daily = pd.read_pickle(data_root / 'sh/daily.pkl')
    if not daily.index.is_unique or list(daily.index.names) != ['code', 'date']:
        raise ValueError('日行情必须使用唯一的 code、date 索引')
    labels = opening_labels(daily[['adj_open', 'suspended', 'volume']], pool)
    if labels.notna().sum() == 0:
        raise ValueError('指定区间内没有可比较的开盘到开盘收益')
    data = factor_inputs(daily, calendar, pool.index.get_level_values('date').max())
    del daily, monthly
    gc.collect()

    output.mkdir(parents=True, exist_ok=False)
    raw_factors = pd.DataFrame(index=pool.index)
    z_factors = pd.DataFrame(index=pool.index)
    full_periods, summaries, yearly = [], [], []
    for number, formula in CANDIDATES.items():
        name = f'Alpha{number:03d}'
        raw = formula(data).reindex(pool.index).replace([np.inf, -np.inf], np.nan)
        normalized = raw.groupby(level='date').transform(preprocess, mad_multiplier=mad_multiplier)
        raw_factors[name], z_factors[name] = raw, normalized
        periods = evaluate(normalized, labels, minimum)
        periods['factor_raw_valid'] = raw.notna().groupby(level='date').sum()
        summary = summarize(periods)
        summaries.append({'factor': name, **summary})
        for year, section in periods.groupby(periods.index.year):
            yearly.append({'factor': name, 'year': int(year),
                           **summarize(section, summary['development_direction'])})
        periods['cumulative_rank_ic'] = periods.rank_ic.cumsum()
        for group in range(1, 6):
            periods[f'q{group}_cumulative_observed_return'] = (1 + periods[f'q{group}']).cumprod() - 1
        full_periods.append(periods.assign(factor=name).reset_index())
        print(f'{name} 已完成', flush=True)

    overview = pd.DataFrame(summaries).sort_values('oriented_rank_icir', ascending=False, na_position='last')
    save = {'summary.csv': overview, 'monthly_metrics.csv': pd.concat(full_periods, ignore_index=True),
            'annual_metrics.csv': pd.DataFrame(yearly), 'factor_matrix_raw.csv': raw_factors.reset_index(),
            'factor_matrix_z.csv': z_factors.reset_index(),
            'label_diagnostics.csv': pool[['entry_date', 'exit_date']].assign(future_return=labels).reset_index(),
            'factor_spearman.csv': z_factors.groupby(level='date').rank().corr(min_periods=minimum).rename_axis('factor').reset_index()}
    for name, table in save.items():
        table.to_csv(output / name, index=False, encoding='utf-8-sig')
    (output / 'run_settings.json').write_text(json.dumps({
        'source': str(data_root), 'market': 'sh', 'first_signal': str(first_signal.date()),
        'returns_known_through': str(known_through.date()), 'minimum_pair_count': minimum,
        'scaled_mad_multiplier': mad_multiplier, 'ddof_zscore': 1, 'industry_neutralization': False,
        'candidates': list(CANDIDATES), 'purpose': 'development_screen',
        'daily_rank_universe': 'Shanghai main board, available inputs',
    }, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-signal', type=pd.Timestamp, required=True)
    parser.add_argument('--known-through', type=pd.Timestamp, required=True)
    parser.add_argument('--minimum-pairs', type=int, default=20)
    parser.add_argument('--mad-multiplier', type=float, default=3.0)
    args = parser.parse_args()
    if (args.first_signal >= args.known_through or args.minimum_pairs < 5
            or not np.isfinite(args.mad_multiplier) or args.mad_multiplier <= 0):
        parser.error('请检查日期区间、最小样本数与MAD参数')
    run(args.data_root, args.output, args.first_signal, args.known_through,
        args.minimum_pairs, args.mad_multiplier)

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine.backtest import run
from engine.course_baseline import execution_candidates, rank_candidates
from engine.data_io import load_daily, load_inputs


from repro_paths import CONFIG, DATA, WORK


def independently_check_signals(panel, targets, daily, data):
    full_calendar = pd.DatetimeIndex(pd.read_csv(data / '源表/trade_calendar_full.csv', parse_dates=['date']).date)
    checks = []
    for date in sorted(targets.date.unique())[:2]:
        sample = panel.loc[panel.date.eq(date) & panel.pool_ok.eq(1)
                           & panel.pb.gt(0) & panel.market_cap.gt(0)].copy()
        pb = sorted(sample.pb)
        cap = sorted(sample.market_cap)

        def average_descending_rank(values, x):
            return len(values) + 0.5 - (bisect_left(values, x) + bisect_right(values, x)) / 2

        ordered = sorted((-(average_descending_rank(pb, row.pb) + average_descending_rank(cap, row.market_cap)),
                          row.code) for row in sample.itertuples())
        top = targets.loc[targets.date.eq(date)].sort_values('rank')
        assert top.code.tolist() == [code for _, code in ordered[:len(top)]]
        window = full_calendar[full_calendar <= date][-20:]
        for row in top.itertuples():
            history = daily.loc[row.code].reindex(window)
            day = history.iloc[-1]
            reconstructed = history.amount.mask(history.suspended.eq(1), 0)
            assert reconstructed.notna().sum() == 20 and reconstructed.mean() >= 10_000_000
            assert np.isclose(reconstructed.mean(), row.amount_20d, rtol=1e-8)
            assert day.suspended == 0 and day.volume > 0 and day.is_st == 0
            if day.list_date >= full_calendar[0]:
                computed_days = int((full_calendar.to_series().ge(day.list_date)
                                     & full_calendar.to_series().le(date)).sum())
                assert computed_days >= 252
            elif len(full_calendar[full_calendar <= date]) < 252:
                raise ValueError('Calendar history does not establish listing age.')
        checks.append(dict(signal_date=str(pd.Timestamp(date).date()),
                           eligible=len(sample), rank_order_matches=True, top_20_window_matches=True))
    return checks


def check_accounts(nav, orders, positions, initial, portfolio_size):
    signed = orders.fill_value.where(orders.side.eq('sell'), -orders.fill_value) - orders.fees
    expected_cash = initial + signed.groupby(orders.date).sum().reindex(nav.date, fill_value=0).cumsum()
    marked = positions.groupby('date').market_value.sum().reindex(nav.date, fill_value=0)
    assert np.allclose(expected_cash, nav.cash, rtol=0, atol=1e-5)
    assert np.allclose(marked.to_numpy() + nav.cash.to_numpy(), nav.equity, rtol=0, atol=1e-5)
    assert orders.loc[orders.status.eq('unfilled'), 'fill_value'].eq(0).all()
    assert orders.loc[orders.side.eq('buy'), 'stamp_duty'].eq(0).all()
    assert not (positions.adjusted_units < 0).any()
    assert nav.cash.ge(0).all()
    assert orders.date.gt(orders.signal_date).all()
    first = orders.loc[orders.date.eq(orders.date.min())]
    assert first.side.eq('buy').all() and len(first) == portfolio_size
    assert np.isclose(first.fill_value.sum() + first.fees.sum() + nav.cash.iloc[0], initial)
    for date in nav.loc[nav.date.dt.year.ne(nav.date.dt.year.shift())].date.iloc[1:]:
        previous = nav.loc[nav.date.lt(date)].iloc[-1]
        before = positions.loc[positions.date.eq(previous.date)].set_index('code').adjusted_units
        after = positions.loc[positions.date.eq(date)].set_index('code').adjusted_units
        day = orders.loc[orders.date.eq(date)]
        changes = day.fill_units.where(day.side.eq('buy'), -day.fill_units).groupby(day.code).sum()
        assert date in set(nav.date.loc[nav.delisting_write_down.eq(0)])
        reconstruction = before.add(changes, fill_value=0).sub(after, fill_value=0)
        assert np.allclose(reconstruction, 0, rtol=0, atol=1e-6)

    limit_checks = []
    for reason, side in [('open_limit_up', 'buy'), ('open_limit_down', 'sell')]:
        blocked = orders.loc[orders.reason.eq(reason) & orders.side.eq(side)]
        for row in blocked.itertuples():
            previous_date = nav.loc[nav.date.lt(row.date), 'date'].iloc[-1]
            units = positions.loc[positions.code.eq(row.code)].set_index('date').adjusted_units
            assert row.fill_value == 0 and units.get(row.date, 0) == units.get(previous_date, 0)
        limit_checks.append(dict(reason=reason, verified_orders=len(blocked)))
    return limit_checks


def risk_metrics(nav):
    output = []
    for col in ['strategy_nav', 'csi300_nav']:
        values = nav[col].to_numpy()
        path = np.r_[1.0, values]
        change = path[1:] / path[:-1] - 1
        vol = np.std(change, ddof=1) * np.sqrt(252)
        drawdown = 1 - path / np.maximum.accumulate(path)
        output.append(dict(series=col, trading_days=len(values), end_nav=path[-1],
                           cumulative_return=path[-1]-1, annualized_return=path[-1]**(252/len(change))-1,
                           annualized_volatility=vol, sharpe_rf_zero=np.mean(change)*252/vol,
                           max_drawdown=drawdown.max(),
                           annualized_one_way_turnover=(nav.one_way_turnover.sum()*252/len(values)
                                                        if col == 'strategy_nav' else np.nan)))
    return pd.DataFrame(output)


def plot_nav(nav, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.7), layout='constrained')
    ax.plot(nav.date, nav.strategy_nav, color='#116b72', lw=1.8, label='Low PB + small cap, equal-weight')
    ax.plot(nav.date, nav.csi300_nav, color='#804a18', lw=1.35, label='CSI 300 (price index)')
    ax.set(title='Shanghai main-board baseline | 2018–2025', ylabel='Net asset value (initial = 1)')
    ax.axhline(1, color='#888888', lw=.75)
    ax.grid(axis='y', color='#dddddd', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='SH main-board low PB + small total market cap baseline')
    parser.add_argument('--config', type=Path, default=CONFIG / 'baseline_sh_v12.json')
    parser.add_argument('--pilot', action='store_true', help='Run through the second rebalance month.')
    parser.add_argument('--start-year', type=int, choices=(2018, 2019), default=2018)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    cfg.update(data_dir=str(DATA), start=f'{args.start_year}-01-01',
               output_dir=str(WORK / f'baseline_{args.start_year}'))
    if (not cfg['fractional_shares'] or cfg['minimum_commission'] != 0
            or cfg['unfilled_policy'] != 'replace_blocked_buys_by_rank_keep_blocked_sells'
            or cfg['terminal_policy'] != 'verified_delisting_zero_main_board_value_zero_cash_recovery'):
        raise ValueError('Config specifies an unsupported execution or delisting policy.')
    data, panel, signal_to_trade, days, csi, events = load_inputs(WORK, cfg)
    if args.pilot:
        first_two = signal_to_trade.iloc[:2]
        days = days[days < signal_to_trade.iloc[2]]
        signal_to_trade = first_two
    count = cfg['portfolio_size']
    ranked = rank_candidates(panel, signal_to_trade)
    candidates = execution_candidates(ranked, count, signal_to_trade)
    initial_top = candidates.loc[candidates['rank'].le(count)]
    daily = load_daily(data, candidates.code.unique())
    checks = independently_check_signals(panel, initial_top, daily, data)
    nav, orders, positions, terminal, chosen, skipped = run(days, daily, panel, candidates, csi, events, cfg)
    limit_checks = check_accounts(nav, orders, positions, cfg['initial_cash'], count)
    target_counts = positions.loc[positions.is_current_target.eq(1)].groupby('date').size()
    assert target_counts.reindex(signal_to_trade.to_numpy()).eq(count).all()
    replacements = chosen.loc[chosen['rank'].gt(count)]
    assert len(replacements) == skipped.in_original_top20.sum()
    assert set(replacements.replacement_for) == set(skipped.loc[skipped.in_original_top20.eq(1), 'code'])
    assert terminal[['new_position_value', 'cash_recovery']].eq(0).all().all()
    assert not set(zip(terminal.date, terminal.code)) & set(zip(positions.date, positions.code))
    assert np.isclose(terminal.prior_mark_value.sum(), nav.delisting_write_down.sum())
    selected_with_mv_conflict = chosen.loc[chosen.mv_inconsistent.eq(1), ['date', 'code', 'rank']]
    clipped = set(events.index[events['类别'].eq('行情截断（非退市）')])
    truncated_exposures = positions.loc[positions.code.isin(clipped), ['code', 'date']]
    audit_summary = dict(
        start=str(days[0].date()), end=str(days[-1].date()), trading_days=len(days), rebalances=len(signal_to_trade),
        strategy_targets=len(chosen), every_rebalance_holds_all_20_targets=True,
        replacements=len(replacements), replacement_months=int(replacements.trade_date.nunique()),
        replacement_reasons=skipped.loc[skipped.in_original_top20.eq(1)].reason.value_counts().to_dict(),
        rebalances_with_frozen_extra_holdings=int((nav.loc[nav.date.isin(signal_to_trade.to_numpy()), 'position_count'] > count).sum()),
        incomplete_order_counts=orders.loc[orders.status.ne('filled')].reason.value_counts().to_dict(),
        held_delisting_count=len(terminal), truncated_codes_ever_held=sorted(truncated_exposures.code.unique()),
        end_cash=float(nav.cash.iloc[-1]), all_daily_cash_positions_reconciled=True,
        first_two_signals=checks, initial_cash=cfg['initial_cash'],
        total_fees=float(nav.fees.sum()), settlement_write_down=float(nav.delisting_write_down.sum()),
        directional_open_limit_checks=limit_checks,
    )
    out = Path(cfg['output_dir'])
    out = out / 'audit' / 'pilot' if args.pilot else out
    audit = out / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    selections = ['date','trade_date','rank','code','pb','market_cap','pb_rank','market_cap_rank',
                  'score','pool_size','eligible_count','pb_source','mv_inconsistent']
    tables = {'selections':chosen[selections + ['execution_rank', 'target_weight', 'replacement_for']],
              'planned_top20':initial_top[selections], 'skipped_candidates':skipped,
              'orders':orders, 'holdings':positions, 'nav':nav,
              'delisting_events':terminal}
    if not args.pilot:
        tables['metrics'] = risk_metrics(nav)
        plot_nav(nav, out / 'nav.png')
    for name, table in tables.items():
        table.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig', float_format='%.12g')
    selected_with_mv_conflict.to_csv(audit / 'selected_mv_conflicts.csv', index=False, encoding='utf-8-sig')
    (audit / 'summary.json').write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (audit / 'config_used.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    del daily
    if not args.pilot:
        paths = ['sh/monthly.csv', 'sh/daily.pkl', '源表/trade_calendar_full.csv', '源表/csi300_daily.csv', '事件清单.csv']
        records = {}
        for name in paths:
            with (data / name).open('rb') as f:
                records[name] = hashlib.file_digest(f, 'sha256').hexdigest()
        (audit / 'input_sha256.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(audit_summary, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()

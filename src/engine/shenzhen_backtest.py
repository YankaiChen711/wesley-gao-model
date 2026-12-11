from math import isclose, isfinite

import pandas as pd


def fees_on(date, config):
    rates = []
    for key in ['transfer_fee', 'stamp_duty_sell']:
        rates.append(next(rate for effective, rate in reversed(config[key])
                          if date.strftime('%Y-%m-%d') >= effective))
    return config['commission_rate'], rates[0], rates[1]


def rebalance(date, signal, ranked, position, cash, last, today, snapshot, config):
    """Trade fractional adjusted-price units against one day's opening book."""
    marks = {}
    status = {}
    for code in sorted(set(position) | set(ranked.code)):
        row = today.loc[code] if code in today.index else None
        if row is None:
            status[code] = (False, False, 'missing_open_quote', None, None)
            if code in position:
                marks[code] = last[code]
            continue
        can_trade = row.suspended == 0 and row.volume > 0 and isfinite(row.adj_open) and row.adj_open > 0
        if can_trade and code not in snapshot.index:
            raise ValueError(f'{date.date()} {code}: opening quote without a monthly execution row.')
        limit_up = limit_down = False
        if code in snapshot.index:
            ref = snapshot.loc[code]
            if can_trade != bool(ref.next_open_tradable):
                raise ValueError(f'{date.date()} {code}: daily and monthly opening tradability disagree.')
            if can_trade:
                if ref.next_open_date != date or not isclose(row.adj_open, ref.next_open_px, rel_tol=1e-8):
                    raise ValueError(f'{date.date()} {code}: daily and monthly adjusted opens disagree.')
                limit_up, limit_down = bool(ref.next_open_limit_up), bool(ref.next_open_limit_down)
                if ref.next_limit_status not in ('unknown', 'unverified'):
                    if bool(ref.ok_tradable_next) != (not limit_up) or bool(ref.ok_sellable_next) != (not limit_down):
                        raise ValueError(f'{date.date()} {code}: inconsistent directional flags.')
        status[code] = (can_trade and bool(ref.ok_tradable_next), can_trade and bool(ref.ok_sellable_next),
                        'suspended_or_no_valid_open' if not can_trade else ('unverified_open_limit_rule' if ref.next_limit_status in ('unknown', 'unverified') else ''), row.open, row.adj_open)
        if code in position:
            marks[code] = row.adj_open if can_trade else last[code]

    count = config['portfolio_size']
    selected, skipped = [], []
    for item in ranked.itertuples(index=False):
        buyable, _, reason, _, _ = status[item.code]
        if buyable or position.get(item.code, 0.0) > 0:
            selected.append(item.code)
            if len(selected) == count:
                break
        else:
            skipped.append(dict(date=date, signal_date=signal, code=item.code, rank=item.rank,
                                in_original_top20=int(item.rank <= count), reason=reason or 'open_limit_up'))
    if len(selected) != count:
        raise ValueError(f'{date.date()}: found only {len(selected)} accessible target names.')
    target_weights = dict.fromkeys(selected, 1 / count)
    original_skips = iter(row['code'] for row in skipped if row['in_original_top20'])
    chosen = ranked.set_index('code', drop=False).loc[selected].reset_index(drop=True).copy()
    chosen['execution_rank'] = range(1, count + 1)
    chosen['target_weight'] = 1 / count
    chosen['replacement_for'] = [next(original_skips) if rank > count else '' for rank in chosen['rank']]

    pretrade = cash + sum(position[code] * marks[code] for code in position)
    commission, transfer, stamp = fees_on(date, config)
    slip = config['slippage']
    orders = []
    sell = []
    buy = []
    for code in sorted(set(position) | set(target_weights)):
        current_value = position.get(code, 0) * marks.get(code, 0)
        difference = pretrade * target_weights.get(code, 0) - current_value
        if difference > 1e-8:
            buy.append((code, difference))
        elif difference < -1e-8:
            sell.append((code, -difference))

    def execute(code, side, requested, scale):
        nonlocal cash
        can_buy, can_sell, reason, raw_open, adj_open = status[code]
        allowed = can_buy if side == 'buy' else can_sell
        slip_multiplier = (1 + slip) if side == 'buy' else (1 - slip)
        gross = requested * scale * slip_multiplier if allowed else 0.0
        commission_paid = gross * commission
        transfer_paid = gross * transfer
        stamp_paid = gross * stamp if side == 'sell' else 0.0
        fee = commission_paid + transfer_paid + stamp_paid
        fill_units = requested * scale / adj_open if gross > 0 else 0.0
        if gross > 0:
            direction = 1 if side == 'buy' else -1
            position[code] = position.get(code, 0.0) + direction * fill_units
            if abs(position[code]) < 1e-10:
                del position[code]
            cash -= direction * gross + fee
        raw_fill = raw_open * slip_multiplier if gross > 0 else None
        order_status = 'filled' if allowed and scale >= 1 - 1e-12 else 'unfilled'
        if allowed and scale < 1 - 1e-12:
            order_status = 'partial' if gross > 0 else 'unfilled'
        orders.append(dict(date=date, signal_date=signal, code=code, side=side, status=order_status,
                           reason=(reason or ('open_limit_up' if side == 'buy' else 'open_limit_down'))
                           if not allowed else ('cash_limit' if order_status != 'filled' else ''),
                           requested_value_at_open=requested, fill_value=gross, fill_units=fill_units,
                           raw_open=raw_open, adjusted_open=adj_open, raw_fill_price=raw_fill,
                           equivalent_shares=gross / raw_fill if raw_fill else 0.0,
                           commission=commission_paid, transfer_fee=transfer_paid, stamp_duty=stamp_paid,
                           fees=fee, cash_after=cash, pretrade_nav=pretrade))

    for code, amount in sell:
        execute(code, 'sell', amount, 1.0)
    needed = sum(amount for code, amount in buy if status[code][0]) * (1 + slip) * (1 + commission + transfer)
    scale = min(1.0, max(0.0, cash) / needed) if needed > 0 else 1.0
    for code, amount in buy:
        execute(code, 'buy', amount, scale)
    if cash < -1e-7 or any(units < 0 for units in position.values()):
        raise ArithmeticError(f'{date.date()}: negative cash or short position.')
    if any(position.get(code, 0.0) <= 0 for code in selected):
        raise ArithmeticError(f'{date.date()}: cash or execution constraints prevented holding all {count} targets.')
    return max(cash, 0.0), orders, pretrade, chosen, skipped


def run(calendar, daily, panel, targets, index_quotes, events, config):
    quotes = daily.swaplevel().sort_index()
    by_signal = {date: frame.set_index('code') for date, frame in panel.groupby('date')}
    by_trade = {date: (frame.date.iloc[0], frame)
                for date, frame in targets.groupby('trade_date')}
    delist = {code: pd.Timestamp(event['date']) for code, event in config['delisting'].items()}
    cash = float(config['initial_cash'])
    position, last = {}, {}
    orders, positions, net_assets, terminal = [], [], [], []
    selections, replacements_skipped = [], []
    csi_open = index_quotes.loc[calendar[0], 'open']
    event_dates = events.last_date.to_dict()
    event_kind = events['类别'].to_dict()

    for date in calendar:
        today = quotes.loc[date]
        losses = 0.0
        for code in list(position):
            if delist.get(code) == date:
                units = position.pop(code)
                value = units * last[code]
                losses += value
                terminal.append(dict(date=date, code=code, adjusted_units_removed=units,
                                     prior_mark_value=value, new_position_value=0.0, cash_recovery=0.0,
                                     reason='delisted_excluded_from_main_board_valuation',
                                     source=config['delisting'][code]['source']))
            elif code not in today.index:
                label = event_kind.get(code, 'unclassified_quote_gap')
                if code in delist and date < delist[code] and event_dates.get(code, date) < date:
                    continue  # Verified exchange exit pending; retain the last mark until delisting.
                raise ValueError(f'{date.date()} {code}: missing held quote ({label}); supply data or a verified event.')
        trades, pretrade = [], None
        if date in by_trade:
            signal, ranked = by_trade[date]
            cash, trades, pretrade, chosen, skipped = rebalance(date, signal, ranked, position, cash,
                                                                last, today, by_signal[signal], config)
            orders.extend(trades)
            selections.append(chosen)
            replacements_skipped.extend(skipped)
            active_targets = set(chosen.code)

        marks = {}
        for code, units in sorted(position.items()):
            if code in today.index and today.loc[code, 'suspended'] == 0:
                close = today.loc[code, 'adj_close']
                if not isfinite(close) or close <= 0:
                    raise ValueError(f'{date.date()} {code}: invalid closing price.')
                last[code] = close
            marks[code] = units * last[code]
        nav = cash + sum(marks.values())
        if not isfinite(nav) or nav <= 0:
            raise ArithmeticError(f'{date.date()}: invalid net assets.')
        positions.extend(dict(date=date, code=code, adjusted_units=position[code], adjusted_mark=last[code],
                              market_value=value, weight=value / nav,
                              is_current_target=int(code in active_targets),
                              stale_mark=int(code not in today.index or today.loc[code, 'suspended'] == 1))
                         for code, value in marks.items())
        buys = sum(row['fill_value'] for row in trades if row['side'] == 'buy')
        sells = sum(row['fill_value'] for row in trades if row['side'] == 'sell')
        net_assets.append(dict(date=date, equity=nav, cash=cash, stock_value=sum(marks.values()),
                               position_count=len(position), strategy_nav=nav / config['initial_cash'],
                               csi300_nav=index_quotes.loc[date, 'close'] / csi_open,
                               delisting_write_down=losses,
                               fees=sum(row['fees'] for row in trades), buy_value=buys, sell_value=sells,
                               one_way_turnover=(buys + sells) / (2 * pretrade) if pretrade else 0.0))

    terminal_columns = ['date', 'code', 'adjusted_units_removed', 'prior_mark_value',
                        'new_position_value', 'cash_recovery', 'reason', 'source']
    skipped_columns = ['date', 'signal_date', 'code', 'rank', 'in_original_top20', 'reason']
    return (pd.DataFrame(net_assets), pd.DataFrame(orders), pd.DataFrame(positions),
            pd.DataFrame(terminal, columns=terminal_columns), pd.concat(selections, ignore_index=True),
            pd.DataFrame(replacements_skipped, columns=skipped_columns))

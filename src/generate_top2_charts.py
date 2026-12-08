
import argparse
from pathlib import Path

from repro_paths import WORK

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


TITLE = '#1B4382'
INK = '#203450'
MUTED = '#4D617A'
GRID = '#DCE5F1'
BLUE = '#2B5D9F'
RED = '#9D403B'
PINK = '#D48B91'
GRAY = '#778597'
COURSE = '#607894'
CSI = '#7A8795'
START = pd.Timestamp('2019-01-02')
END = pd.Timestamp('2025-12-31')
SERIES = [('沪深300', 'csi300'), ('课程基准', 'course'), ('Top2策略', 'top2')]


def configure_font():
    for filename in ('msyh.ttc', 'msyhbd.ttc'):
        path = Path('C:/Windows/Fonts') / filename
        if path.is_file():
            fonts.fontManager.addfont(path)
    plt.rcParams.update({
        'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
        'text.color': INK, 'axes.labelcolor': MUTED,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.unicode_minus': False, 'svg.fonttype': 'path',
    })


def read_backtest(model_nav, course_nav):
    def read(name):
        return pd.read_csv(name, parse_dates=['date']).set_index('date')

    top = read(model_nav)
    course = read(course_nav)
    pd.testing.assert_index_equal(top.index, course.index)
    np.testing.assert_allclose(top.csi300_nav, course.csi300_nav, rtol=0, atol=1e-11)
    nav = top[['strategy_nav', 'csi300_nav']].rename(columns={'strategy_nav': 'top2',
                                                              'csi300_nav': 'csi300'})
    nav['course'] = course.strategy_nav
    assert nav.index.is_unique and nav.index.is_monotonic_increasing
    assert nav.index[0] == START and nav.index[-1] == END and len(nav) == 1699
    assert np.isfinite(nav.to_numpy()).all() and nav.gt(0).all().all()

    month_ends = nav.groupby(nav.index.to_period('M')).last()
    year_ends = nav.groupby(nav.index.year).last()
    monthly = month_ends / month_ends.shift(fill_value=1.0) - 1
    annual = year_ends / year_ends.shift(fill_value=1.0) - 1
    cumulative = nav.iloc[-1] - 1
    compounded = (1 + monthly).groupby(monthly.index.year).prod() - 1
    np.testing.assert_allclose(compounded, annual, atol=1e-12, rtol=0)
    np.testing.assert_allclose((1 + annual).prod() - 1, cumulative, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(monthly.index, pd.period_range('2019-01', '2025-12', freq='M'))
    return nav, monthly, annual, cumulative


def add_header(fig, title, subtitle):
    fig.patches.append(Rectangle((.039, .857), .007, .099, transform=fig.transFigure,
                                 facecolor='#6386C4', edgecolor='none'))
    fig.text(.057, .932, title, fontsize=26, weight='bold', color=TITLE, va='center')
    fig.text(.057, .879, subtitle, fontsize=11.4, color=MUTED, va='center')
    fig.add_artist(plt.Line2D([.043, .965], [.846, .846], transform=fig.transFigure,
                              linewidth=1, color=GRID))


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.65)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#BAC7D9')
    ax.tick_params(labelsize=9, length=0, pad=7)


def save_figure(fig, folder, name):
    for extension in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def make_overview(nav, annual, cumulative, folder):
    paths = pd.concat([pd.DataFrame(1.0, index=[START - pd.Timedelta(days=1)], columns=nav.columns), nav])
    returns = paths.pct_change().iloc[1:]
    annualized = nav.iloc[-1] ** (252 / len(nav)) - 1
    volatility = returns.top2.std(ddof=1) * np.sqrt(252)
    sharpe = returns.top2.mean() * 252 / volatility
    drawdown = paths.top2 / paths.top2.cummax() - 1
    relative = paths.top2 / paths.csi300 - 1
    annual_excess = annual.top2 - annual.csi300
    annualized_excess = annualized.top2 - annualized.csi300

    fig = plt.figure(figsize=(16, 9), facecolor='white')
    add_header(fig, '数据回测表现  |  2019年1月–2025年12月',
               '百分位 Top2 · 20 只  /  沪市主板  /  84 次月度调仓  /  扣交易费后')
    ax = fig.add_axes([.085, .46, .535, .32])
    dd = fig.add_axes([.085, .154, .535, .199], sharex=ax)
    twin = ax.twinx()
    style_axis(ax)
    style_axis(dd)
    for key, name, color, width, ls in [
        ('top2', 'Top2 策略', RED, 2, '-'),
        ('course', '课程基准', COURSE, 1.3, '-'),
        ('csi300', '沪深300', CSI, 1.25, '--'),
    ]:
        ax.plot(paths.index, paths[key], color=color, lw=width, ls=ls, label=name)
        ax.annotate(f'{paths[key].iloc[-1]:.2f}', (END, paths[key].iloc[-1]),
                    xytext=(7, 0), textcoords='offset points', va='center', fontsize=9.3,
                    weight='bold', color=color, clip_on=False)
    twin.plot(paths.index, relative, lw=1.15, color='#357BAB', ls=(0, (5, 3)),
              label='累计超额（右轴）', alpha=.82)
    # Reserve a small date margin for endpoint labels.
    limits = (START - pd.Timedelta(days=12), END + pd.Timedelta(days=160))
    ax.set_xlim(*limits)
    ax.set_ylim(.86, 4.65)
    twin.set_ylim(min(-.48, relative.min() - .055), max(2.45, relative.max() + .08))
    twin.set_yticks([-.25, 0, .5, 1, 1.5, 2])
    twin.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    twin.tick_params(labelsize=9, colors='#357BAB', length=0, pad=7)
    twin.spines[['left', 'bottom', 'top']].set_visible(False)
    twin.spines['right'].set_color(GRID)
    ax.set_ylabel('累计净值', fontsize=11)
    twin.set_ylabel('相对沪深300', color='#357BAB', fontsize=10, labelpad=8)
    lines = ax.lines + twin.lines
    ax.legend(lines, [line.get_label() for line in lines], loc='upper left', frameon=False,
              fontsize=9.1, ncol=2, handlelength=2.15)
    ax.tick_params(labelbottom=False)
    dd.fill_between(paths.index, drawdown, 0, color='#8E9FB8', alpha=.80, linewidth=0)
    dd.plot(paths.index, drawdown, color='#657B9A', lw=.72)
    dd.set_ylim(-.30, .009)
    dd.set_yticks([0, -.1, -.2, -.3])
    dd.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    dd.set_ylabel('策略回撤', fontsize=11)
    dd.set_xticks(pd.date_range('2019-01-01', '2025-01-01', freq='YS'))
    dd.xaxis.set_major_formatter(mdates.DateFormatter('%Y年'))
    worst = drawdown.idxmin()
    dd.annotate(f'最深回撤 {drawdown.min():.2%}', (worst, drawdown.min()),
                xytext=(29, -12), textcoords='offset points', va='center',
                color=INK, fontsize=9.2, arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': .8})

    card = fig.add_axes([.698, .515, .267, .265])
    card.set_axis_off()
    card.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=.035',
                                  transform=card.transAxes, facecolor=BLUE, edgecolor='none'))
    metrics = [
        ('累计收益', f'{cumulative.top2:.2%}'), ('年化波动', f'{volatility:.2%}'),
        ('年化收益', f'{annualized.top2:.2%}'), ('最大回撤', f'{-drawdown.min():.2%}'),
        ('年化收益差 · 沪深300', f'{100 * annualized_excess:+.2f} pp'), ('夏普比率', f'{sharpe:.2f}'),
    ]
    for i, (label, value) in enumerate(metrics):
        x = [.077, .559][i % 2]
        y = [.867, .558, .250][i // 2]
        card.text(x, y, label, color='#DBE7FA', fontsize=9.6, va='center', transform=card.transAxes)
        card.text(x, y - .153, value, color='white', fontsize=16.4, weight='bold', va='center',
                  transform=card.transAxes)

    bars = fig.add_axes([.704, .155, .253, .281])
    style_axis(bars)
    x = np.arange(len(annual))
    for offset, values, color, label in [
        (-.18, annual.top2, RED, '年度收益（%）'),
        (.18, annual_excess, PINK, '收益差（pp）'),
    ]:
        rectangles = bars.bar(x + offset, values, width=.32, color=color, label=label, zorder=3)
        for bar, value in zip(rectangles, values):
            dy = 3 if value >= 0 else -4
            bars.annotate(f'{100*value:.0f}', (bar.get_x()+bar.get_width()/2, value),
                          xytext=(0, dy), textcoords='offset points', ha='center',
                          va='bottom' if value >= 0 else 'top', fontsize=7.6, color=INK)
    bars.axhline(0, lw=.75, color='#9CADC4')
    bars.set_xticks(x, annual.index.astype(str), rotation=0)
    bars.set_ylim(-.275, .545)
    bars.set_yticks([-.2, 0, .2, .4])
    bars.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bars.set_title('年度收益与相对沪深300的收益差', loc='left', fontsize=10.4, y=1.115)
    bars.legend(loc='lower left', bbox_to_anchor=(0, 1.006), frameon=False, ncol=2,
                fontsize=8, handlelength=1)
    fig.text(.057, .091,
             f'年化收益差 · 课程基准：{(annualized.top2-annualized.course)*100:+.2f} pp'
             f'     |     期末净值：Top2 {nav.top2.iloc[-1]:.2f} / 课程基准 {nav.course.iloc[-1]:.2f} / 沪深300 {nav.csi300.iloc[-1]:.2f}',
             fontsize=10.2, color=TITLE)
    fig.text(.057, .053,
             '2019年1月2日开盘起点为1.00。累计超额为策略净值 ÷ 沪深300净值 − 1；年度收益差为同年两者收益相减。',
             fontsize=9.0, color=MUTED)
    save_figure(fig, folder, '图1_回测业绩总览_2019–2025')


def make_calendar_table(monthly, annual, cumulative, folder):
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    add_header(fig, '数据回测表现  |  2019年1月–2025年12月',
               '逐月收益表  /  Top2 策略与课程基准已扣交易费  /  沪深300为价格指数')
    ax = fig.add_axes([.043, .115, .923, .693])
    widths = [1.12, 1.76] + [1] * 12 + [2.12]
    edges = np.r_[0, np.cumsum(widths)]
    header = 1.15
    body = 21
    footer = 1.18
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(header+body+footer, 0)
    ax.axis('off')
    cmap_min = min(annual[c].min() for _, c in SERIES)
    cmap_max = max(annual[c].max() for _, c in SERIES)
    value_scale = max(abs(cmap_min), cmap_max)

    def cell(left, right, y, h, bg, edge='#D6E1EE'):
        ax.add_patch(Rectangle((left, y), right-left, h, facecolor=bg, edgecolor=edge, lw=.55))

    def value_text(x, y, value, emphasized=False, size=8.35, signed=False):
        rounded = round(value * 100, 2) or 0.0
        s = f'{rounded:+.2f}%' if signed else f'{rounded:.2f}%'
        ax.text(x, y, s, ha='center', va='center', fontsize=size,
                weight='bold' if emphasized else 'normal',
                color='#873E3E' if rounded < 0 else INK, zorder=4)

    for i, label in enumerate(['年份', '序列', *(f'{m}月' for m in range(1, 13)), '年度累计']):
        cell(edges[i], edges[i+1], 0, header, '#3D619C', edge='#748FB7')
        ax.text((edges[i]+edges[i+1])/2, header/2, label, ha='center', va='center',
                color='white', fontsize=9.7, weight='bold')

    for group_index, (year, year_months) in enumerate(monthly.groupby(monthly.index.year)):
        top = header + group_index * 3
        cell(edges[0], edges[1], top, 3, '#DDE8F8')
        ax.text((edges[0]+edges[1])/2, top+1.5, f'{year}年', ha='center', va='center',
                fontsize=10, weight='bold', color=TITLE)
        for j, (label, key) in enumerate(SERIES):
            y = top+j
            emphasis = key == 'top2'
            bg = '#EDF3FB' if emphasis else 'white'
            cell(edges[1], edges[2], y, 1, bg)
            ax.text(edges[1]+.12, y+.50, label, va='center', fontsize=8.9,
                    weight='bold' if emphasis else 'normal')
            for i, (_, m) in enumerate(year_months.iterrows(), 2):
                cell(edges[i], edges[i+1], y, 1, bg)
                value_text((edges[i]+edges[i+1])/2, y+.50, m[key], emphasis)
            cell(edges[-2], edges[-1], y, 1, '#F5F7FC')
            ret = annual.at[year, key]
            # One common bar scale and a shared zero for every annual return.
            zero = edges[-2] + widths[-1]*.42
            w = ret / value_scale * widths[-1]*.42
            ax.add_patch(Rectangle((zero + min(0, w), y+.255), abs(w), .49,
                                   facecolor='#DDA7A9' if ret < 0 else '#A6BEE4', alpha=.78,
                                   linewidth=0, zorder=3))
            value_text((edges[-2]+edges[-1])/2, y+.50, ret, True, 8.55, signed=True)
        ax.hlines(top+3, 0, edges[-1], color='#B5C8E2', lw=.78, zorder=5)

    y = header+body
    cell(0, edges[2], y, footer, '#3D619C', edge='#748FB7')
    ax.text(edges[2]/2, y+footer/2, '区间累计收益', ha='center', va='center',
            fontsize=10, color='white', weight='bold')
    total_group = (edges[-1]-edges[2]) / 3
    for j, (label, key) in enumerate(SERIES):
        left = edges[2]+j*total_group
        right = left+total_group
        highlight = key == 'top2'
        cell(left, right, y, footer, '#2B5D9F' if highlight else '#DEE8F8')
        ax.text((left+right)/2, y+footer/2, f'{label}  {cumulative[key]:+.2%}',
                ha='center', va='center', fontsize=9.7,
                weight='bold', color='white' if highlight else TITLE)

    fig.text(.047, .069,
             '2019年1月从首个交易日开盘的初始净值1.00算起，其余月份按相邻月末净值计算。年度和区间收益按月收益复利计算，表中数字已四舍五入。',
             fontsize=9.0, color=MUTED)
    save_figure(fig, folder, '图2_逐月收益表_2019–2025')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backtests', type=Path, help='包含两份历史日净值 CSV 的目录')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    configure_font()
    if args.backtests:
        model_nav = args.backtests / 'nav_model_pct20.csv'
        course_nav = args.backtests / 'nav_fixedrank.csv'
    else:
        model_nav = WORK / 'out_trio/nav_P_pct_top2.csv'
        course_nav = WORK / 'baseline_2019/nav.csv'
    nav, monthly, annual, cumulative = read_backtest(model_nav, course_nav)
    args.output.mkdir(parents=True, exist_ok=True)
    make_overview(nav, annual, cumulative, args.output)
    make_calendar_table(monthly, annual, cumulative, args.output)
    monthly.rename_axis('月份').rename(columns={'top2':'Top2策略','course':'课程基准','csi300':'沪深300'}).to_csv(
        args.output / '逐月收益底表_2019–2025.csv', encoding='utf-8-sig', float_format='%.12g')
    print('月数',len(monthly), '首月', monthly.iloc[0].to_dict(), '区间累计', cumulative.to_dict())

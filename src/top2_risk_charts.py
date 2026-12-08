"""Report figures for the Shanghai Top2 risk and attribution study."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


PALETTE = ['#a34238','#32618b','#7a8593']
INK = '#173352'
GRID = '#dce4eb'


def canvas(title, subtitle, rows=1):
    fig, axes = plt.subplots(rows,1,figsize=(13.33,7.5), squeeze=False)
    fig.subplots_adjust(left=.115,right=.952,bottom=.13,top=.78,hspace=.42)
    fig.text(.074,.92,title,fontsize=27,fontweight='bold',color=INK)
    fig.text(.074,.86,subtitle,fontsize=11,color='#42586b')
    for ax in axes.flat:
        ax.grid(axis='y',color=GRID,linewidth=.7)
        ax.set_axisbelow(True)
        for side in ['top','right','left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(length=0,pad=6)
    return fig, axes[:,0]


def done(fig, output, name, note):
    fig.text(.074,.05,note,fontsize=9,color='#42586b')
    fig.savefig(output/(name+'.png'),dpi=192,facecolor='white')
    plt.close(fig)


def dates(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.margins(x=.015)


def make_charts(out, nav, dd, rolling, periods, stress, exposures, attr, linked, costs):
    for name in ('msyh.ttc','msyhbd.ttc'):
        font_manager.fontManager.addfont('C:/Windows/Fonts/'+name)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    out = out / '图表'
    out.mkdir(exist_ok=True)
    fig,(ax,) = canvas('策略回撤与恢复','沪市主板｜百分位 Top2、课程固定排名与沪深 300 价格指数｜2019–2025')
    for color,key in zip(PALETTE,dd):
        ax.plot(dd.index,dd[key],color=color,lw=1.25,label=key)
    main = periods.loc[periods.model.eq(nav.columns[0])].iloc[0]
    ax.scatter(main.trough, main.drawdown,s=38,color=PALETTE[0],zorder=5)
    ax.annotate(f'{main.trough:%Y-%m-%d}\n最大回撤 {main.drawdown:.2%}',(main.trough,main.drawdown),
                xytext=(20,-44),textcoords='offset points',color=PALETTE[0],
                arrowprops={'arrowstyle':'-','color':PALETTE[0]})
    ax.scatter(main.recovery, 0,s=28,color=PALETTE[0],zorder=5)
    ax.annotate(f'{main.recovery:%Y-%m-%d} 恢复前高',(main.recovery,0),
                xytext=(14,15),textcoords='offset points',fontsize=9,color=PALETTE[0],
                arrowprops={'arrowstyle':'-','color':PALETTE[0]})
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    dates(ax)
    ax.legend(loc='lower left',frameon=False,ncol=3)
    done(fig,out,'01_策略回撤与恢复','回撤以每日净值相对历史峰值计算，初始净值为 1。')

    fig,(a,b) = canvas('滚动波动率与市场敏感度','用每日收益追踪风险随时间的变化｜沪市主板 2019–2025',2)
    for color,key in zip(PALETTE,nav):
        a.plot(rolling.index,rolling['vol_'+key],color=color,lw=1.1,label=key)
    a.set_title('63 个交易日滚动年化波动率',loc='left',fontsize=12)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc='upper right',frameon=False,ncol=3,fontsize=9)
    b.plot(rolling.index,rolling.beta252,color=PALETTE[0],lw=1.4)
    b.axhline(1.,color='#6e7d89',linestyle='--',lw=.9)
    b.set_title('策略对沪深 300 的 252 个交易日滚动 Beta',loc='left',fontsize=12)
    for axis in (a,b): dates(axis)
    done(fig,out,'02_滚动波动率与Beta','Beta 由策略与指数收益的协方差除以指数收益方差计算。')

    fig,(ax,) = canvas('沪深 300 表现最弱的六个月','按指数月收益由低到高排序，比较两套选股组合在同月的表现')
    xx=np.arange(len(stress))
    for j,(color,key) in enumerate(zip(PALETTE,stress)):
        ax.bar(xx+(j-1)*.23,stress[key],.21,color=color,label=key)
    ax.set_xticks(xx,stress.index.strftime('%Y-%m'))
    ax.axhline(0,color='#455763',lw=.9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncol=3,loc='best')
    done(fig,out,'03_市场压力月份','用首笔交易前净值 1 算 2019 年 1 月收益，共 84 个月。压力月由沪深 300 月收益选定。')

    fig,(a,b) = canvas('组合的市值与行业暴露','用每次调仓完成后的开盘权重衡量集中度',2)
    a.plot(exposures.date,exposures.small_quintile_weight,color=PALETTE[0],lw=1.5,label='最小市值 20% 组')
    a.plot(exposures.date,exposures.top_sector,color=PALETTE[1],lw=1.3,label='权重最高的已识别行业')
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,ncol=2,fontsize=10)
    b.plot(exposures.date,1/exposures.hhi,color=PALETTE[1],lw=1.5)
    b.axhline(20,color=PALETTE[2],lw=.9,ls='--')
    b.set_title('等效持股数量',loc='left',fontsize=12)
    for ax in (a,b): dates(ax)
    done(fig,out,'04_组合集中度与风格','市值按原始总市值排序。等效持股数量以股票市值为权重分母，行业使用信号日可见分类。')

    fig,(ax,) = canvas('回测收益的因子与交易归因','百分位 Top2｜以初始净值为基准的复利链接贡献')
    columns=['intercept','VAL_BP','SIZE_MV','Top1','Top2','stock_residual','out_of_pool','fees','delisting']
    names=['截距','低 PB','小市值','滚动第 1 因子','滚动第 2 因子','个股残差','池外持仓','交易费','退市减记']
    values=linked[columns].sum()
    yy=np.arange(len(values))
    ax.barh(yy,values,color=[PALETTE[1] if x>=0 else PALETTE[0] for x in values],height=.62)
    lo,hi=ax.get_xlim()
    for y,v in zip(yy,values):
        ax.text(v+(.025 if v>=0 else -.025),y,f'{v*100:+.1f} pp',
                va='center',ha='left' if v>=0 else 'right',fontsize=10)
    ax.set_xlim(lo-.21,hi+.21)
    ax.set_yticks(yy,names)
    ax.invert_yaxis()
    ax.axvline(0,color='#455763',lw=.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val,_:f'{100*val:.0f}'))
    ax.set_xlabel('对累计收益的贡献（百分点）')
    done(fig,out,'05_全期收益归因','截距表示因子居中时的拟合收益。滚动因子的身份随年度切换，归因属于样本内解释。')

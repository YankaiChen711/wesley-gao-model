"""Print-ready SVG and PNG exhibits for the factor analysis."""

from html import escape
import os
from pathlib import Path

import numpy as np
from qtpy.QtCore import QByteArray
from qtpy.QtGui import QFontDatabase, QImage, QPainter
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import QApplication


INK, MUTED, GRID = '#16333b', '#4c626a', '#dbe6e5'
TEAL, RED = '#007f78', '#ad5150'
COLORS = ['#397e8c','#1f516e','#008b7c','#6d9e77','#cb9450','#a56464']
MISSING = '#94a2aa'


class Figure:
    def __init__(self, folder, file, title, subtitle, foot):
        self.folder = folder
        self.file = file
        self.svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" role="img">',
                    f'<title>{escape(title)}</title><desc>{escape(subtitle + " " + foot)}</desc>',
                    '<rect width="1280" height="720" fill="white"/>']
        self.rect(64, 46, 8, 42, TEAL)
        self.text(86, 83, title, 35, bold=True)
        self.text(86, 118, subtitle, 18, MUTED)
        self.line(72, 663, 1208, 663, GRID)
        self.text(72, 692, foot, 15, MUTED)

    def text(self, x, y, value, size=17, color=INK, anchor='start', bold=False):
        self.svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-family="Microsoft YaHei" '
                        f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, fill, stroke='none', sw=1):
        self.svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, w=1):
        self.svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')

    def save(self):
        data = ('\n'.join([*self.svg, '</svg>'])).encode('utf-8')
        renderer = QSvgRenderer(QByteArray(data))
        assert renderer.isValid(), self.file
        (self.folder / (self.file + '.svg')).write_bytes(data)
        image = QImage(2560, 1440, QImage.Format.Format_RGB32)
        image.fill(0xffffffff)
        painter = QPainter(image)
        try:
            painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
            renderer.render(painter)
        finally:
            painter.end()
        assert image.save(str(self.folder / (self.file + '.png')))


def blended(base, t):
    t = float(np.clip(t, 0, 1))
    return '#'+''.join(f'{round(250 + (int(base[i:i+2], 16) - 250) * t):02x}' for i in [1,3,5])


def scoring(folder, scores, sample):
    foot = '已完成持有期的月度统计。年度选因子使用各自的三年训练窗。'
    fig = Figure(folder,'01_六项得分构成','单因子评分与六项得分构成',
                 f'{sample}。粗体为固定的低 PB 和小市值因子。',foot)
    order = scores.index
    keys = ['s_cov','s_ic','s_ir','s_win','s_mono','s_turn']
    captions = ['覆盖率 10','|RankIC| 25','|年化 ICIR| 25','IC 胜率 15','单调性 15','换手 10']
    for j, (color, caption) in enumerate(zip(COLORS, captions)):
        fig.rect(190 + 159*j, 153, 17, 17, color)
        fig.text(214 + 159*j, 169, caption, 16)
    left, width = 271, 814
    fig.text(left+width+15,647,'分',15,MUTED)
    for x in range(0,101,20):
        xloc = left + x*width/100
        fig.line(xloc,194,xloc,623)
        fig.text(xloc,647,x,15,MUTED,'middle')
    for idx, name in enumerate(order):
        y = 196+33*idx
        fig.text(251,y+16,name,17,INK,'end',name in ['VAL_BP','SIZE_MV'])
        start = left
        for color, val in zip(COLORS, scores.loc[name,keys]):
            segment = val*width/100
            fig.rect(start,y,segment,23,color)
            start += segment
        fig.text(start+8,y+17,f'{scores.at[name,"total"]:.1f}',16)
    fig.save()


def heatmaps(folder, plan, years, corr, sample):
    fig = Figure(folder,'02_历年滚动评分与Top2','年度 Top2 来自当时可见的三年数据',
                 '每列为实际适用年度。蓝绿色边框标出得分最高的两个新增因子。',
                 '* 2018 为同规则延伸。2019–2025 与 11 月 30 日正式交付一致，各年有效训练月份为 34。')
    factors = [n for n in years.factor.unique() if n not in ['VAL_BP','SIZE_MV']]
    pivot = years.pivot(index='factor',columns='year',values='total')
    for j, year in enumerate(plan.index):
        x = 260+112*j
        if year == 2018:
            fig.rect(x-5,163,113,459,'#f2f4f5')
        fig.text(x+51,190,f'{year}*' if year == 2018 else year,20,INK,'middle',True)
        for i, fname in enumerate(factors):
            v, y = pivot.at[fname,year], 207+i*38
            top = fname in plan.loc[year,['first','second']].to_list()
            fig.rect(x,y,103,31,blended(TEAL,(v-20)/105),TEAL if top else 'none',2.6)
            fig.text(x+51,y+22,f'{v:.1f}',17,INK,'middle',top)
            if j==0:
                fig.text(x-15,y+22,fname,17,INK,'end')
    fig.save()

    pick = list(dict.fromkeys([*plan['first'],*plan['second'],'VAL_BP','SIZE_MV']))
    rolling_corr = plan.at[2024, 'correlation']
    fig = Figure(folder,'05_入选因子秩相关','入选与固定因子的秩相关',
                 f'{sample}。按月对因子名次求相关，再取各月均值。',
                 f'每对因子每月至少有 50 只共同样本。VOL_IVOL 与 VOL_STD60 在 2024 年训练窗的平均相关为 {rolling_corr:.2f}。')
    for i,x in enumerate(pick):
        fig.text(325+92*i,185,x,15,INK,'middle',True)
        fig.text(269,225+47*i,x,16,INK,'end')
        for j,y in enumerate(pick):
            v=corr.at[x,y]
            fill=blended(TEAL if v>=0 else RED,.55*abs(v)) if np.isfinite(v) else GRID
            outlined = {x,y} == {'VOL_IVOL','VOL_STD60'}
            fig.rect(282+92*j,198+47*i,86,40,fill,TEAL if outlined else 'none',2)
            fig.text(325+92*j,225+47*i,f'{v:+.2f}' if np.isfinite(v) else '缺失',16,INK,'middle')
    fig.save()
    return pick


def small_panels(folder, months, pick, scores, sample):
    for grouping, filename, title, subtitle, note in [
        (False,'03_月度RankIC','入选与固定因子的月度 RankIC','月末因子名次与下一持有期收益名次的相关系数。',
         '蓝绿色为正，红色为负，灰标为缺失。右上角为有效月份的平均 RankIC。'),
        (True,'04_五分组平均收益','入选与固定因子的五分组收益',
         '月末按因子得分从低到高分五组，先算组内等权收益，再对月度结果取均值。',
         '第 1 组得分最低，第 5 组得分最高。右上角为高低组月均收益差，未扣交易费用。'),
    ]:
        fig = Figure(folder,filename,title,f'{sample}。{subtitle}',note)
        fields = ['q1','q2','q3','q4','q5']
        data = scores.loc[pick,fields].to_numpy() if grouping else months.loc[months.factor.isin(pick),'ic'].to_numpy()
        increment = .005 if grouping else .1
        cap = np.ceil(max(np.nanmax(np.abs(data)),increment)/increment)*increment
        for ix, name in enumerate(pick):
            x, y = 75+(ix%3)*396, 158+(ix//3)*164
            width, height = 342, 99
            zero = y+32+height/2
            fig.text(x,y+17,name,18,INK,bold=True)
            tag = f'5−1组 {scores.at[name,"spread"]:+.2%}' if grouping else f'均值 {scores.at[name,"ic"]:+.3f}'
            fig.text(x+width,y+17,tag,15,MUTED,'end')
            for value in (-cap, 0, cap):
                tick = zero-value/cap*height/2
                fig.line(x+37,tick,x+width,tick,MUTED if value == 0 else GRID)
                label = f'{value:.1%}' if grouping else f'{value:.1f}'
                fig.text(x+31,tick+4,label,11,MUTED,'end')
            block = months.loc[months.factor.eq(name)]
            series = scores.loc[name,fields] if grouping else block.ic
            step = (width-37)/len(series)
            for k,v in enumerate(series):
                bar_x = x+37+step*k
                if np.isfinite(v):
                    h = v/cap*height/2
                    fig.rect(bar_x,min(zero,zero-h),step*(.72 if grouping else .93),abs(h),TEAL if v>=0 else RED)
                elif not grouping:
                    fig.rect(bar_x,zero+height/2-4,max(2,step*.88),4,MISSING)
                if grouping:
                    fig.text(bar_x+step*.36,y+146,k+1,13,MUTED,'middle')
            if not grouping:
                for year in [2015,2018,2021,2024]:
                    inds = np.flatnonzero(block.date.dt.year.eq(year))
                    if len(inds):
                        fig.text(x+37+step*inds[0],y+147,year,12,MUTED,'middle')
        fig.save()


def coverage_plot(folder,scores,sample):
    fig = Figure(folder,'06_覆盖率与分组换手','月度覆盖率与最高分组换手',
                 f'{sample}。覆盖率和换手率均按月计算后取均值。',
                 '覆盖率分母为当月有有效收益标签的股票。换手为相邻有效月份最高 20% 组的成员更替率。')
    for x, col, title, color in [(235,'coverage','有效收益样本内的因子覆盖率',TEAL),
                                  (745,'turnover','最高 20% 组的成员更替率',COLORS[4])]:
        fig.text(x,181,title,20,INK,bold=True)
        for p in [0,.25,.50,.75,1]:
            a=x+p*370
            fig.line(a,193,a,624)
            fig.text(a,647,f'{p:.0%}',14,MUTED,'middle')
        for j, name in enumerate(scores.index):
            y=197+33*j
            val=scores.at[name,col]
            fig.rect(x,y,370*val,21,color)
            digits = 3 if .9995 <= val < 1 else 1
            fig.text(x+370*val+6,y+16,f'{val:.{digits}%}',14)
            if col=='coverage':
                fig.text(x-14,y+16,name,16,INK,'end')
    fig.save()


def make_charts(out, scores, plan, years, months, corr):
    app = QApplication.instance() or QApplication([])
    windows_fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for name in ('msyh.ttc', 'msyhbd.ttc'):
        font = windows_fonts / name
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
    target = out / '因子图'
    target.mkdir(exist_ok=True)
    sample = f'沪市 v12 原口径｜信号月 {months.date.min():%Y-%m} 至 {months.date.max():%Y-%m}'
    scoring(target, scores, sample)
    pick = heatmaps(target, plan, years, corr, sample)
    assert len(pick) == 9
    small_panels(target, months, pick, scores, sample)
    coverage_plot(target, scores, sample)

# 韦斯利高模型 · 期末考核代码

策略面向沪市主板。每到月末，把低 PB、小总市值和两项年度滚动入选信号分别转成截面百分位，再等权合成。目标持有 20 只，下一交易日开盘调仓。课堂固定排名为策略对照，沪深 300 价格指数为市场参照。

**复现数据**。百度网盘提取码为 `nthx`。 [下载韦斯利高模型复现 data](https://pan.baidu.com/s/1paHSlsPFL8pSWbHrjRIY7g?pwd=nthx)

[数据文件清单、解压路径和 SHA-256 校验值](data/README.md) · [结果目录](results/)

## 快速核对

以下命令在仓库根目录运行。本地验证环境为 Python 3.13.9，依赖版本见 `requirements.txt`。图表使用中文字体，Windows 可用微软雅黑。用附带的日净值快照即可重建主对比和展示图。

```powershell
python -m pip install -r requirements.txt
python -X utf8 src/compare_course.py --reference
python -X utf8 src/generate_top2_charts.py --backtests results/backtest --output output/reference_charts
python -X utf8 src/product_analysis.py --reference
```

## 从行情重跑

按[数据说明](data/README.md)放好普通 v12 文件后，依序运行。输出默认写到 `output/`，可通过环境变量 `QUANT_WORK_DIR` 指定其他位置。`results/` 是报告引用的历史结果和核对底表。

```powershell
python -X utf8 src/compute_factors.py
python -X utf8 src/run_trio.py --final-only
python -X utf8 src/run_from2018.py
python -X utf8 src/run_baseline.py --start-year 2019
python -X utf8 src/run_baseline.py --start-year 2018
python -X utf8 src/compare_course.py
python -X utf8 src/top2_factor_materials.py
python -X utf8 src/generate_top2_charts.py --output output/charts
python -X utf8 src/product_analysis.py
```

`out_trio/` 提供 2019–2025 Top2 日净值、年度名单、股票得分及订单。`out_cmp/` 提供 2018–2025 Top2 日净值。`baseline_2019/` 与 `baseline_2018/` 各自重新建仓。`factor_materials/` 输出正式标签下的因子筛选、RankIC、分组收益与图，`product/` 输出产品费、容量压力与基金对比。`comparison/` 的月收益表沿用历史对比脚本的算法，2019–2025 展示图的 84 个月收益由日净值重建，包含 2019 年 1 月的首期收益。

若需要报告的持仓数量网格和配对检验，再执行下列命令。结果在 `output/out_grid/`。

```powershell
python -X utf8 src/run_pct_grid.py
python -X utf8 src/analyze_grid.py
```

正式横截面收益归因与修正版标签敏感性需修正版月表。按前文先生成普通版因子矩阵和两个策略的回测，再执行下列命令，输出到 `output/risk/` 和 `output/factor_materials_repaired/`。

```powershell
python -X utf8 src/top2_risk_attribution.py --repaired data/v12_repaired/sh/monthly.csv
python -X utf8 src/top2_factor_materials.py --repaired-monthly data/v12_repaired/sh/monthly.csv --output output/factor_materials_repaired
```

## 深市跨市场验证

深市验证沿用沪市每年选定的两项候选因子，在深市主板股票池内重新计算四项因子的百分位，并与同市场的低 PB、小市值固定排名策略比较。回测覆盖 2020-03-02 至 2025-12-31，共 1,419 个交易日、70 次月度调仓。

| 序列 | 期末净值 | 年化收益 | 最大回撤 |
| --- | ---: | ---: | ---: |
| 深市百分位 Top2 | 4.3459 | 29.81% | 28.34% |
| 深市课程基准 | 2.8882 | 20.73% | 43.54% |
| 沪深 300 价格指数 | 1.1666 | 2.77% | 45.60% |

[深市绩效表](results/cross_market/深市回测绩效.csv) · [分年收益](results/cross_market/深市分年收益.csv) · [净值与回撤图](results/cross_market/深市净值与回撤对照.png)

将[深市数据](data/README.md#深市跨市场验证数据)放到 `data/sz_validation/`，在仓库根目录运行下列命令。程序在读取行情前校验 5 个输入文件的 SHA-256，使用仓库内的沪市年度因子名单、执行配置和经公告核实的深市摘牌日期。输出写入 `output/sz_validation/`。

```powershell
python -X utf8 src/run_sz_pct20_validation.py
```

数据保存在其他目录时，运行 `python -X utf8 src/run_sz_pct20_validation.py --data "你的深市数据目录"`。

从原始行情重算后，两套策略的成交明细、逐日净值、分年收益和报告绩效与交付结果一致。部分中间因子分数和覆盖率与历史评分缓存存在差异，逐月持仓的股票名单和排名一致。

## 对账口径

| 区间 | Top2 扣交易费后年化 | 固定排名扣交易费后年化 |
|---|---:|---:|
| 2019–2025 | 23.28% | 17.63% |
| 2018–2025 | 16.24% | 11.02% |

- 两个区间的 Top2 逐日净值与历史结果一致。普通版因子构建生成 170,569 行月末记录，正式年度名单与交付表一致，2019–2025 年 123,538 条综合分通过核对。
- 2019–2025 年固定排名从 v12 重跑时，`600175.SH` 于 2020-08-14 减记，历史净值快照在当天未减记。其余交易日的策略净值相同。两版末净值、年化收益与最大回撤一致，波动、夏普和 Beta 等日频统计有小幅差异。2018–2025 的 v12 固定排名净值与本地独立基准回测一致。组员早期对比表部分日频统计与该独立基准有小幅差异。历史对比表保留当时的计算值，`compare_course.py` 默认报告从 v12 重跑的指标。归因脚本使用 2019–2025 年历史固定排名净值对齐报告口径。
- 已用[组员补交的修正版月表](data/README.md)重跑归因和标签敏感性。回测日净值、84 期组合实际收益和年度入选因子均与原结果一致。三个月的归因分项存在小幅差异，单月分项最大差约 0.00093 个百分点。修正版月度 RankIC 的部分数值也有小幅差异。`results/` 保留报告当时采用的结果。
- 因子公式参考 Zura Kakushadze 的《101 Formulaic Alphas》，并使用小组适配的量价因子与课程 Python 回测框架。费率与容量是课程产品分析假设。基金净值来源见[数据说明](data/README.md)。

# 数据获取与校验

**百度网盘下载**。提取码为 `nthx`。 [韦斯利高模型复现 data](https://pan.baidu.com/s/1paHSlsPFL8pSWbHrjRIY7g?pwd=nthx)

普通 v12 沪市数据、归因复现补件和深市跨市场验证数据按下列路径放置。深市数据待小组补传至同一网盘分享目录。

```text
data/
├── v12/                         普通版，生成正式 Top2、课堂固定排名和原标签的因子检验
│   ├── 事件清单.csv
│   ├── sh/
│   │   ├── daily.pkl
│   │   └── monthly.csv
│   └── 源表/
│       ├── csi300_daily.csv
│       └── trade_calendar_full.csv
├── v12_repaired/                复现正式收益归因与修正版标签敏感性
│   └── sh/
│       └── monthly.csv
└── sz_validation/               复现深市跨市场验证
    ├── 事件清单.csv
    ├── sz/
    │   ├── daily.pkl
    │   └── monthly.csv
    └── 源表/
        ├── csi300_daily.csv
        └── trade_calendar_full.csv
```

普通版对应 `量化数据_v12_20261122.zip` 的沪市部分。在原项目目录中已有解压文件 `数据/v12/`，可打包现有五个输入文件。沪市主流程使用上述五个普通版文件，基金对比另用本页末尾的三组公开基金数据。

修正版由小组提供，网盘请同时放 `归因复现补件_沪市修正版月度数据.zip`。本地原压缩包保存在期末考核项目的 `数据/`。解压后把其中的 `Alpha101_v12_修正版/sh/monthly.csv` 放到 `data/v12_repaired/sh/monthly.csv`。该表包含 `open_to_open_return`、`open_label_valid`、`open_label_entry_date` 和 `open_label_exit_date`。

| 普通版文件（相对于 `data/v12`） | SHA-256 |
|---|---|
| `sh/daily.pkl` | `65ed790d672e19c758a3f36370aab7707222ad877a9e491abdf150868020c29e` |
| `sh/monthly.csv` | `5f502db6ed236921a71d19986655ee782a44f458de212183c03e82742efdcbe5` |
| `源表/csi300_daily.csv` | `62981e35bc52cb793ea959f0b8c70de7ebac400a52b11173f4a9d08427509f20` |
| `源表/trade_calendar_full.csv` | `9a578fa42b8eb98fee5088f6d7e96457a351f84e7456d827bb07bbe30e25af8f` |
| `事件清单.csv` | `1e4bf29cdf26749b33fcba059742c15d2cf95573c9c78b5f5885c6eeb40c1aad` |

修正版压缩包 SHA-256 为 `60b18e7762a7b71061b91b3c065abdd98cdecf96337d7df9d24cd1e43d7a4617`，解压后的 `data/v12_repaired/sh/monthly.csv` SHA-256 为 `753638a54e1087634e4c1faf842e968f035e810f1bc44b9cb029bde4ed4a9950`。

在仓库根目录用 PowerShell 复核普通版和修正版文件。确认哈希后再读取小组提供的 `daily.pkl`。

```powershell
Get-ChildItem -LiteralPath data/v12 -Recurse -File | Get-FileHash -Algorithm SHA256
Get-FileHash -LiteralPath data/v12_repaired/sh/monthly.csv -Algorithm SHA256
```

如复用本地已有行情目录，可在运行前设置 `$env:QUANT_DATA_DIR` 为普通版 `v12` 的绝对路径，修正版通过脚本参数指定。因子矩阵和股票池由 `src/compute_factors.py` 从普通版行情重新生成。

## 深市跨市场验证数据

深市验证使用修正版深市日行情 `sz/daily.pkl`、月度股票池 `sz/monthly.csv` 和深市验证包中的 `事件清单.csv`。交易日历和沪深 300 日行情与普通 v12 沪市包逐字节一致，可以复用这两份 `源表/` 文件。`事件清单.csv` 请使用深市验证包提供的版本。

将深市数据包中的 5 个文件放入 `data/sz_validation/`，保留 `sz/` 和 `源表/` 子目录。脚本会用[深市输入校验清单](../config/sz_input_sha256.json)核对这 5 个文件。沪市年度因子名单、回测参数和已核实的深市摘牌信息随代码提供。

## 公募基金数据

`funds/` 包含 001917、001980、000172 的净值日期和公开披露的日增长率。小组从东方财富天天基金取得序列，并用东方财富基金排行和雪球基金年度业绩核对。程序先按全序列重建分红再投资净值，再取 2019–2025 年共同交易日。

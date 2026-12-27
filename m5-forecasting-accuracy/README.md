# M5 Forecasting — Accuracy

从原始数据重放预测，记录每次改动在哪些窗口奏效，再把本地回测和 Kaggle 成绩对齐。项目预测 30,490 条商品 × 门店序列未来 28 天的日销量，用完整 12 层 WRMSSE 评分。当前版本和历史对照的外部成绩见 [Kaggle 回执索引](evidence/SUBMISSIONS.md)。

**第一次读这个项目，从[从选题到最后一次提交](evidence/FROM_START.md)开始。** 这里按实际顺序还原了选题原因、第一次读数据和校对评分、最早的四轮实验、首个可重放提交，以及每次公私榜反转后我们改了什么。要快速定位某轮代码或输出，可直接打开[实验索引](evidence/EXPERIMENTS.md)。

## 从原始数据生成提交文件

在本目录运行。训练环境使用 Python 3.12，依赖版本锁定在 `work/m5/requirements.txt`。下载需使用已接受竞赛规则的 Kaggle 账号。

```shell
python -m pip install -r work/m5/requirements.txt
kaggle competitions download -c m5-forecasting-accuracy -p data
python work/m5/replay_final_models.py --archive data/m5-forecasting-accuracy.zip --outputs outputs/replay
```

默认重放已通过历史确认的 364 天基线，加 25% 独立门店日总量和 50% 独立部门份额。生成 60,980 行、29 列的 CSV，以及带成员哈希、销量截止和文件哈希的 manifest。并行训练两个区块，内存紧张时可传 `--workers 1`。加上 `--variants incumbent volume_25` 会同时生成门店总量版。两份 364 天 CSV 已从原始 ZIP 重放，SHA-256 与实际 Kaggle 提交一致。 [原始竞赛数据](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) · [重放校验](evidence/replay-364-manifest.json)

用上一步生成的 364 天 CSV 重放两份 728 天比较版本。提交的原版本使用同一份冻结基线。

```shell
python work/m5/replay_final_models.py --archive data/m5-forecasting-accuracy.zip --outputs outputs/comparisons --variants history_728_full history_728_totals --incumbent-csv outputs/replay/M5-department-volume-shares-submission.csv --incumbent-sha256 8be135316893d77832cabe057775b018f5817ed29b75dc009bdb20515320cc40
```

| 提交区块 | 最后可见的销量 | 预测区间 |
| --- | --- | --- |
| `validation` | `d_1913` | `d_1914`–`d_1941` |
| `evaluation` | `d_1941` | `d_1942`–`d_1969` |

`calendar.csv` 提供日历和 SNAP，`sell_prices.csv` 提供比赛给定的周价格。两个区块分别从对应的销量文件切片。评分以起点前 28 天的销额计算权重，按 12 层汇总预测，再求 WRMSSE。数据、预测 CSV 和模型缓存保存在本地。 [原始评估规则](https://www.kaggle.com/competitions/m5-forecasting-accuracy/overview/evaluation)

## 读代码和实验记录

| 从哪里开始 | 做什么 |
| --- | --- |
| [run_experiment.py](work/m5/run_experiment.py) · [m5_metrics.py](work/m5/m5_metrics.py) | 数据连接、预测起点、基础特征、12 层打分 |
| [run_history_extension.py](work/m5/run_history_extension.py) · [run_store_day_mix.py](work/m5/run_store_day_mix.py) | 底层训练快照，100 树估门店日总量，200 树估店内商品份额 |
| [run_independent_store_volume.py](work/m5/run_independent_store_volume.py) · [run_department_volume_shares.py](work/m5/run_department_volume_shares.py) | 70 条门店 × 部门汇总序列，门店总量和部门份额混合 |
| [run_bottom_history_ab.py](work/m5/run_bottom_history_ab.py) · [replay_final_models.py](work/m5/replay_final_models.py) | 一年与两年覆盖对照，提交 CSV 的独立重放入口 |
| [实验路线](evidence/EXPERIMENTS.md) | 从题面和第一条基线到各轮淘汰与保留决策 |

`evidence/results/` 是便于阅读的聚合结果快照，`evidence/run-records/` 保留历史协议锁、筛选决策与校验清单。旧实验脚本及 `RUN*.txt` 保留原命令和目录结构，部分脚本需要前序步骤生成的本地缓存，分层事后审计还需要主办方归档。建议从上面的端到端重放入口开始。 [主办方复盘和归档](https://github.com/Mcompetitions/M5-methods)

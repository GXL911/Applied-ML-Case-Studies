# 实验索引与复现入口

本索引列出 E001–E049，并给未另编号的时间、分组和重放诊断定位。读研究动机、反例和决策见 [从题面到当前进展](FROM_PROBLEM_TO_E040.md)。同一行内的结论按其对应开发窗口或官方迟交口径阅读。

| 编号 | 唯一改动或对照 | 观察和去向 | 证据及入口 |
| --- | --- | --- | --- |
| E001 | 391 列交易字段，CPU LightGBM。先随机与单次后段，再加约 30 天空档和等量训练复核 | 时间后段 0.910716，三窗空档均值 0.883105，作为早期固定参照 | [第一轮](../reports/FIRST_ROUND.md) · [三窗](../reports/ROLLING_RESULTS.md) · [基线](../baseline.py) · [滚动](../rolling_validation.py) |
| E002 | 旧宽键 `card1 + card2 + addr1` 的严格过去累计次数 | 同一时间后段 0.907979，低于 E001 | [第一轮](../reports/FIRST_ROUND.md) · [代码](../baseline.py) |
| E003 | 加有无身份行标志 | 三窗均值 0.882021 | [身份结果](../reports/IDENTITY_RESULTS.md) · [代码](../identity_experiment.py) |
| E004 | E003 继续加入 40 个对齐身份字段 | 三窗均值 0.881091 | [身份结果](../reports/IDENTITY_RESULTS.md) · [代码](../identity_experiment.py) |
| E005 | 固定旧键和产品的过去 90 天金额偏离 | 整体三窗均降，均值 0.880813 | [金额结果](../reports/TRANSACTION_DRIFT_RESULTS.md) · [代码](../amount_history_experiment.py) |
| E006 | 固定训练行，按近期性以 60 天半衰期加权 | 三窗均值 0.884945。更早窗口方向有变化 | [五路对照](../reports/PARALLEL_EXPERIMENT_RESULTS.md) · [扩展验证](../reports/PROXY_VALIDATION_EXTENSION_RESULTS.md) · [代码](../parallel_experiments.py) |
| E007 | 近期产品构成重加权 | 三窗整体皆降，均值 0.881505 | [结果](../reports/PARALLEL_EXPERIMENT_RESULTS.md) · [代码](../parallel_experiments.py) |
| E008 | 移除 `D1`–`D15` | 三窗均降，均值 0.878501 | [结果](../reports/PARALLEL_EXPERIMENT_RESULTS.md) · [代码](../parallel_experiments.py) |
| E009 | 15 叶 LightGBM | 两窗 AUC 提高，整体 AP 平均 −0.007792 | [结果](../reports/PARALLEL_EXPERIMENT_RESULTS.md) · [代码](../parallel_experiments.py) |
| E010 | 时间锚点代理键的严格过去次数 | 均值 0.882335 | [结果](../reports/PARALLEL_EXPERIMENT_RESULTS.md) · [代码](../parallel_experiments.py) |
| E011 | 旧宽键 × 严格过去五项行为统计 | 三窗均值 0.882277 | [2×2](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_behavior_experiment.py) |
| E012 | D1 锚点 × 严格过去五项统计 | 三窗均值 0.881505 | [2×2](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_behavior_experiment.py) |
| E013 | 旧宽键 × 完整批次五项统计 | 三窗均值 0.881333 | [2×2](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_behavior_experiment.py) |
| E014 | D1 锚点 × 完整批次五项统计 | 三窗均值 0.887379。首个迟交 Private 0.901322。后续组特征参照 | [2×2](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_behavior_experiment.py) |
| E015 | 只保留 E014 批次同键次数 | 三窗均值 0.881366 | [消融](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_count_ablation.py) |
| E016 | 保留 E014 其余四列，移除显式次数 | 三窗均值 0.887282。早窗 W0 掉分 | [消融](../reports/PROXY_BEHAVIOR_RESULTS.md) · [代码](../proxy_count_ablation.py) |
| E017 | E014 锚点加入产品 | 早窗有改进，长批次方向变化。Private 0.900856 | [键和历史](../reports/PROXY_REFINEMENT_RESULTS.md) · [代码](../refine_proxy_validation.py) |
| E018 | 原锚点，所有后续参考限制 14 天 | W0、84 天的 AUC 与 AP 均低于 E014 | [结果](../reports/PROXY_REFINEMENT_RESULTS.md) · [代码](../refine_proxy_validation.py) |
| E019 | 加产品的锚点，后续参考限制 14 天 | 两处低于其完整批次对照 E017 | [结果](../reports/PROXY_REFINEMENT_RESULTS.md) · [代码](../refine_proxy_validation.py) |
| E020 | E014 加宽键及同产品锚点的四列金额位置 | 三场整体 AUC 均下降 | [金额 2×2](../reports/PROXY_GROUP_FEATURES_RESULTS.md) · [代码](../proxy_group_features.py) |
| E021 | E014 加 C14 与 V 字段的三列组内一致性 | 三场整体 AUC 均下降 | [一致性 2×2](../reports/PROXY_GROUP_FEATURES_RESULTS.md) · [代码](../proxy_group_features.py) |
| E022 | E020、E021 合用 | 140 天 AUC +0.001732，Private 0.902202 | [合用结果](../reports/PROXY_GROUP_FEATURES_RESULTS.md) · [代码](../proxy_group_features.py) |
| E023 | E014 加 `交易日 − D15` | 两个长窗整体回落 | [起点对照](../reports/D15_ORIGIN_RESULTS.md) · [代码](../d15_origin_experiment.py) |
| E024 | E014 加同锚点起点一致率 | 两个长窗整体回落 | [一致率对照](../reports/D15_ORIGIN_RESULTS.md) · [代码](../d15_origin_experiment.py) |
| E025 | 起点和一致率合用 | 140 天为正交互，整体仍下降 | [合用结果](../reports/D15_ORIGIN_RESULTS.md) · [代码](../d15_origin_experiment.py) |
| E026 | E014 只加交易日 | W0 点估计优于 D15 三臂。两个长窗回落 | [日期对照](../reports/D15_ORIGIN_RESULTS.md) · [代码](../d15_origin_experiment.py) |
| E027 | E014 同样五列改用唯一 D3 回指链 | 112 天整体 +0.002514，140 天 −0.002006 | [严格链](../reports/D3_CHAIN_RESULTS.md) · [代码](../d3_chain_experiment.py) |
| E028 | 严格链无同伴时整块回退粗组 | 112 与 140 天整体仍弱于 E014 | [回退对照](../reports/D3_CHAIN_RESULTS.md) · [代码](../d3_chain_experiment.py) |
| E029 | 固定 E014，仅对指定新键 W 撤掉无严格链支撑的粗组特征 | 测试改动 64,148 行，Private 0.903559 | [规则重放](../reports/D3_UNSUPPORTED_PEERS_REPLAY.md) · [提交构建](../kaggle_e029_submission.py) |
| E030 | 保留原 `card1`，加训练频数 | 两个长窗整体下降 | [频数对照](../reports/CARD1_FREQUENCY_RESULTS.md) · [代码](../card1_frequency_experiment.py) |
| E031 | 训练频数替换模型原 `card1`，锚点仍用原键 | 四个本地场景提升，Private 0.909364 | [频数结果](../reports/CARD1_FREQUENCY_RESULTS.md) · [代码](../card1_frequency_experiment.py) |
| E032 | 保留原 `card1`，加完整批次频数 | 三个开发场景弱于 E014 | [频数对照](../reports/CARD1_FREQUENCY_RESULTS.md) · [代码](../card1_frequency_experiment.py) |
| E033 | E014 只删原 `card1` 模型输入 | 四窗复现 E031 大部分 AUC 增益 | [删列对照](../reports/E031_BOTTLENECK_RESULTS.md) · [代码](../e031_bottleneck_audit.py) |
| E034 | E031 移除模型输入中的 `addr1` | 三长窗均值 +0.001428，方向混合 | [类别策略](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E035 | E031 用训练频数替换模型输入中的 `addr1` | 三窗点估计提高，`W` AP 均值增量 +0.004490 | [结果](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E036 | E031 只删 `card2` | 三窗整体均提高，Private 0.912241 | [结果](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E037 | E031 用训练频数替换原 `card2` | 三窗整体均提高，均值略弱于 E036 | [结果](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E038 | E031 加近期权重 | 三长窗平均 −0.000402 | [结果](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E039 | E031 类别平滑设为 40 | W3 `W` AP 0.274364，Public 0.941146，Private 0.910940 | [结果](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E040 | E031 删 `card2` 并设 `cat_smooth=40` | 当前基线，Public 0.938807，Private 0.912659 | [基线](../reports/E040_CURRENT_BASELINE.md) · [全量生成](../kaggle_adaptive_submission.py) |
| E041 | E031 在 `addr1`、`card2` 合并低频类别 | 三窗整体方向混合，84 天下滑 | [低频对照](../reports/E031_ADAPTIVE_RESULTS.md) · [代码](../e031_adaptive_experiment.py) |
| E042 | 固定 E040 和 E039 名次 75%/25% 融合 | 四窗 AUC、`W` AP 点估计提高。文件已核，归档待评 | [融合](../reports/E040_CURRENT_BASELINE.md) · [代码](../kaggle_e042_candidate.py) |
| E043 | E040 加同锚点下一笔完整间隔 | 四窗改善仅有更晚同伴的新锚点 `W` 组内 AUC，整体一窗回落 | [间隔结果](../reports/E040_PEER_TIMING_RESULTS.md) · [代码](../e040_peer_timing_experiment.py) |
| E044 | E040 加严格 D3 链同伴标志 | W3 整体 −0.002932 | [链标志结果](../reports/E040_PEER_TIMING_RESULTS.md) · [代码](../e040_peer_timing_experiment.py) |
| E045 | E043 与 E044 合用 | W3 整体 −0.003949 | [合用结果](../reports/E040_PEER_TIMING_RESULTS.md) · [代码](../e040_peer_timing_experiment.py) |
| E046 | E040 只加有无后一笔 | 完整间隔在 84 天、W3 优于该二值表示 | [可用性对照](../reports/e040_peer_availability_results.json) · [代码](../e040_peer_availability_check.py) |
| E047 | E040 加一小时内有无后一笔 | W3 整体 −0.000723 | [短间隔](../reports/E040_SHORT_PEER_RESULTS.md) · [代码](../e040_short_peer_experiment.py) |
| E048 | E040 加一小时内精确间隔，更远合并 | W3 整体 +0.000482，目标组 −0.004919 | [短间隔](../reports/E040_SHORT_PEER_RESULTS.md) · [代码](../e040_short_peer_experiment.py) |
| E049 | E040 加一天内精确间隔，更远合并 | W3 整体 +0.000139，目标组 −0.007516 | [短间隔](../reports/E040_SHORT_PEER_RESULTS.md) · [代码](../e040_short_peer_experiment.py) |

## 未另编号的对照与复核

| 研究内容 | 证据 |
| --- | --- |
| 空档损失的正负配对分解，身份、代理键、产品、金额和缺失模式 | [三窗](../reports/ROLLING_RESULTS.md) · [误排](../reports/TRANSACTION_DRIFT_RESULTS.md) |
| 更早 W−1/W0 和 W1 截止的 84 天复核。固定同一 W3 比较等量较近历史 | [结果](../reports/PROXY_VALIDATION_EXTENSION_RESULTS.md) · [等量协议](../reports/MATCHED_HISTORY_PROTOCOL.md) |
| 固定窗口前缀改变整批长度，并交换训练模型与评分特征 | [压力测试](../reports/PROXY_LONG_BATCH_RESULTS.md) · [重放](../reports/proxy_long_batch_replay.json) |
| 评分批次完整时，训练特征用完整、前 84 天或仅训练历史 | [训练范围](../reports/PROXY_TRAIN_CONTEXT_RESULTS.md) |
| D3 路线的局部重排、无严格链支持时撤掉粗组输入，与评分掩码的跨模型复查 | [局部重排](../reports/D3_CHAIN_RESULTS.md) · [评分掩码](../reports/D3_UNSUPPORTED_PEERS_REPLAY.md) · [E031–E040 复查](../reports/E031_ADAPTIVE_RESULTS.md) |
| E031 的 200/300/400 棵树前缀、E036/E040 的 W3 前缀及 `W` 高分段对照 | [轮数和掩码](../reports/E031_BOTTLENECK_RESULTS.md) · [W3 补充复查](../reports/e040_head_review.json) |
| E040 目标组局部重排、以及短间隔对照的组内和跨组配对分解 | [局部重排](../reports/e040_peer_timing_targeted_replay.json) · [短间隔复核](../reports/E040_SHORT_PEER_RESULTS.md) |

## 复现与归档边界

从 IEEE-CIS 目录运行。实验使用 Python 3.11 和 [固定依赖](../requirements.txt)。用已接受竞赛规则的账号下载数据，并在该目录构建审计、基线和三窗。 [竞赛规则](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)

```powershell
python -m pip install -r requirements.txt pytest
python -m pytest -q
kaggle competitions download ieee-fraud-detection -p data/raw/download
python baseline.py --unpack data/raw/download/ieee-fraud-detection.zip
python baseline.py --audit-only
python baseline.py --threads 8
python rolling_validation.py --workers 3
```

后续入口使用各报告中记载的上游本地运行目录。对于接收运行目录的入口，按对应报告传入本机已生成的目录。后期部分入口直接读取归档 JSON 中的历史目录、运行收据和模型指纹，精确历史重放依赖原工作区的本地产物。从干净检出重新执行时，先生成上游，再用新运行的路径和收据开展重跑。这里保留历史记录用于对照。仓库追踪源码、测试、协议、汇总和指纹。官方数据、逐交易预测、模型、提交 CSV 和原始 notebook 依竞赛资料的访问规则由本地保管。 [首轮报告](../reports/FIRST_ROUND.md) · [滚动协议](../reports/ROLLING_PROTOCOL.md) · [仓库数据规范](../../COMPETITION_STANDARDS.md)

本次用暂存树的干净检出运行全部 31 项测试、Ruff 和官方数据审计。五个数据文件的指纹、交易及身份覆盖、空档都与首轮记录一致。首轮拆分的 590,540 行和字段类型逐项相同。此次重建的 Parquet 文件字节指纹与历史文件不同，因此精确重放仍使用对应历史运行记录和校验和。

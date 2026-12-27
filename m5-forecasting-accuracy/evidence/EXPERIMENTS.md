# 从基线到外部核验

按实际发生顺序阅读开题、数据、首轮和随后的选模决策，见 [M5 从选题到最后一次提交](FROM_START.md)。本页按实验主题索引结果。

我们把完整 WRMSSE 当作晋级指标，用分层分数和同窗预测解释原因。熟悉的窗口用于筛选和解释。保留窗在筛选前登记，赛后 Kaggle 的原公榜和私榜作为外部对照。凡使用真实销量替换预测的结果，均记为事后敏感度分析。

| 阶段 | 问题与结果 | 记录 |
| --- | --- | --- |
| 初始基线 | 校验数据、截止、聚合权重及提交格式。对照全局与按门店训练，保留全局模型。 | [Round 01](results/M5-Round01-results.json) |
| 误差走读与递归 | 检查间歇序列和起点可用数据。直接与递归融合在开发有收益，历史确认明显退步。 | [Round 02](results/M5-Round02-results.json) · [Round 03](results/M5-Round03-results.json) |
| 季节与损失 | 用同预算比较同期样本、Poisson 与 Tweedie。同期取样的改善在历史窗和原评估窗有出入。 | [季节损失试验](results/M5-seasonal-tweedie-results.json) · [快照替换](results/M5-snapshot-replacement-results.json) |
| 训练轮数与日量 | 拆开门店日销量和店内商品比例。100/200 树混合取得私榜 0.62908。 | [学习曲线](results/M5-boosting-rounds-results.json) · [混合回执](results/M5-store-day-mix-kaggle-result.json) |
| 底层覆盖 | 168 → 364 天在一次历史确认退步，比较版本在原私榜到 0.60269。 | [原评估回执](results/M5-model-repair-kaggle-results.json) · [历史确认](run-records/history-extension/confirmation.json) |
| 独立汇总预测 | 用门店 × 部门预测调整门店日量并保留近停业规则。部门份额后续通过感恩节确认，组合私榜 0.59519。 | [日量回测](results/M5-store-closure-guard-results.json) · [部门六窗](results/M5-department-volume-shares-results.json) · [独立确认](results/M5-department-volume-shares-confirmation.json) |
| 周内日形状 | 真值校正显示全网共同节奏误差集中。SNAP 节奏、普通月内日期、全网周内份额及限定节日的方案未达到晋级门槛。 | [SNAP](results/M5-snap-phase-timing-results.json) · [全网份额](results/M5-network-weekly-shares-results.json) · [节日审计](results/M5-network-weekly-shares-event-audit.json) |
| 364 → 728 天 | 固定特征、训练轮数和融合权重。完整版本四窗两胜两负，晚春主筛平均改善 0.00265，未进入已锁定的历史确认。后续 Kaggle 比较另见回执。 | [开发 A/B](results/M5-bottom-history-ab-development.json) · [预测分解](results/M5-bottom-history-ab-attribution.json) · [锁定记录](run-records/bottom-history-ab/protocol_lock.json) |

覆盖实验在开发窗重放已缓存的 364 天基线，并验证和已记录分数一致。728 天训练生成 22,196,720 行。只采用 728 天门店日总量的外部对照直接使用新预测的门店日总量，店内归一化商品比例来自 364 天完整基线。

研究路线的主要变化是从调整现成输出，回到训练日期覆盖、目标相对时间以及不同序列共享样本的方式。早期四特征实验回答的是追加目标日滞后的边际收益。用目标日对齐的销量块替换起点销量块属于后续问题。 [四特征结果](results/M5-target-relative-lags-results.json) · [冠军论文](https://doi.org/10.1016/j.ijforecast.2021.11.007)

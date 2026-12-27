# IEEE-CIS Fraud Detection

站在交易发生时，给每个 `TransactionID` 估计 `isFraud` 的风险。官方评分使用 ROC-AUC。交易表与身份表按 `TransactionID` 关联，身份行仅覆盖一部分交易。`TransactionDT` 是相对时间，可用于排序和间隔，无法直接对应日历日期。 [官方数据](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [竞赛评分](https://www.kaggle.com/competitions/ieee-fraud-detection/overview/prizes) · [仓库研究协议](../RESEARCH_PROTOCOL.md)

**当前模型基线为 E040**，Kaggle 迟交 `59168114`，Private AUC **0.912659**。后续实验与它做配对比较。E042 为固定权重排名融合的待评候选。 [基线与剩余误排](reports/E040_CURRENT_BASELINE.md)

- [从题面到 E040 与 E049](docs/FROM_PROBLEM_TO_E040.md) · 从数据和空档开始，串起每轮假说、实验、误排与决策。
- [E001–E049 实验索引与复现入口](docs/EXPERIMENT_INDEX.md) · 逐项定位代码、对照、负结果和历史产物依赖。
- [高分方案代码走读](reports/WINNING_SOLUTIONS.md) · 冠军、亚军及其他高分方案的原始资料和本地对照。

**时间验证已推进到固定三窗。** 首轮无空档时间切分的 E001 为 **0.910716 AUC**。带约 30 天空档的三个 28 天窗口中，E001 的等权平均为 **0.883105**，作为后续开发对照。 [第一轮结果](reports/FIRST_ROUND.md) · [三窗结果和误差分解](reports/ROLLING_RESULTS.md)

在相同的三窗上，单独加入身份覆盖和继续加入身份字段均已验证。两种做法的平均 AUC 为 **0.882021**、**0.881091**，项目保留 E001。 [身份表结果](reports/IDENTITY_RESULTS.md)

交易误排集中在 `W` 产品内部，也集中在缺身份且已见代理键组内。相对同键历史的金额偏离 E005 三窗全部降分，平均 AUC 为 **0.880813**。 [误排诊断与 E005 对照](reports/TRANSACTION_DRIFT_RESULTS.md)

同批完成五个竞争方案，近期训练样本加权的 E006 平均 AUC 为 **0.884945**，整体与 `W` 产品组三窗都提高。E006 留作后续复核。 [五路对照](reports/PARALLEL_EXPERIMENT_RESULTS.md)

已核对冠军、亚军及两支高分队的方案与关键代码，并在冻结三窗复查本地代理键覆盖。 [高分方案代码走读](reports/WINNING_SOLUTIONS.md)

代理键与可用范围的 2×2 对照中，锚点键使用完整未标注批次的 E014 达到 **0.887379** 平均 AUC。移除显式次数的 E016 达到 **0.887282**，同样三窗提高。两个方案属于离线批次开发。 [主对照与消融结果](reports/PROXY_BEHAVIOR_RESULTS.md)

扩展验证发现 E014 在 84 天固定截止批次仍提高 **0.002946 AUC**，在更早的 W0 却下降 **0.002513**。固定 W3 后，等量近期历史比旧历史提高 **0.055224 AUC**。 [时间复核与瓶颈](reports/PROXY_VALIDATION_EXTENSION_RESULTS.md)

进一步给锚点分组加入产品，E017 在 W0 与 84 天整体 AUC 都超过 E014。全历史保持为当前训练参照。 [训练历史与锚点规则对照](reports/PROXY_REFINEMENT_RESULTS.md)

延长批次后，E017 相对 E014 的 `W` AP 在 112 天下滑、140 天提高。固定 W0 截止与前 84 天评价交易时，扩大未标注批次仍会改变该比较的方向。 [更长批次复核](reports/PROXY_LONG_BATCH_RESULTS.md)

固定完整评分特征后，只给 E017 的训练特征加入前 84 天的未标注输入，在 112 天改善 `W` AP，在 140 天则下降。两个批次的尾段均下降，保留 E014 完整版作为主参照。 [训练范围对照](reports/PROXY_TRAIN_CONTEXT_RESULTS.md)

八次 Kaggle 迟交均已评分。E040 的 Private **0.912659** 和 E039 的 Public **0.941146** 分别为项目最高。E040 的 Private 比 E031 高 **0.003295**。 [线上评分与复核](reports/KAGGLE_BATCH_RESULTS.md)

冠军启发的 2×2 中，金额参照和组内一致性合用的 E022 在 140 天提高 **0.001732 AUC**，在另两个场景整体 AUC 点估计下降。 [组特征对照](reports/PROXY_GROUP_FEATURES_RESULTS.md)

`D15` 起点与同锚点一致率的三个候选在 W0 的整体 AUC 点估计提高，在 112 天和 140 天均回落。两处长窗的 `W` AP 上升与 `W` AUC 下降同时出现，保留 E014 作为实验对照。 [D15 结果与交易日对照](reports/D15_ORIGIN_RESULTS.md)

用 `D3` 唯一回指筛同伴，严格链 E027 在 W0 与 112 天提高整体 AUC，140 天下滑。训练已见粗键的 `W` 交易在 112 天的 AP 降幅明显。 [D3 回指及覆盖结果](reports/D3_CHAIN_RESULTS.md)

E029 复用全量 E014，仅重新评分符合规则的 **64,148** 条正式测试交易。频数实验中，E031 用训练侧频数替换原 `card1`，在更晚截止的 84 天复查提高 **0.019960 AUC**。 [E029 文件核对](reports/KAGGLE_E029_CANDIDATE.md) · [频数对照与复查](reports/CARD1_FREQUENCY_RESULTS.md)

补做仅移除 `card1` 的 E033 后，四个本地场景复现了 E031 的大部分 AUC 增益。现有 E031 的误排集中在训练未见粗锚、批次内重复的 `W` 交易。较晚的 W3 复查保留了 400 棵树在 `W` 高分段的优势。 [瓶颈审计](reports/E031_BOTTLENECK_RESULTS.md)

六路对照与自适应组合完成。E040 在 W3 整体 AUC 达 **0.910607**。补跑的 E039 在 W3 整体 AUC 为 **0.909297**，`W` AP 提高到 **0.274364**。 [类别与训练策略对照](reports/E031_ADAPTIVE_RESULTS.md)

E040 的下一笔间隔和 D3 链标志 2×2 已完成。间隔 E043 四窗均改善只有较晚同伴的新键 `W` 组内 AUC，并在晚截止的 84 天和 W3 整体优于二值可用性对照。 [间隔与链证据结果](reports/E040_PEER_TIMING_RESULTS.md)

E040 的短间隔三臂对照完成。W3 中一小时截断的整体 AUC 接近全范围间隔，但目标组正例的跨组排序收益消失。E040 仍是正式基线。 [短间隔与跨组配对](reports/E040_SHORT_PEER_RESULTS.md)

## 第一轮要回答的问题

同一套交易字段和模型，从随机切分换成较早交易训练、较晚交易验证，分数变化多少？再看代理键重现和身份表覆盖在两种切分中有什么差异。真实客户身份不可见。 `card1`、`card1 + card2 + addr1` 以及再加 `P_emaildomain` 只用于观察重复结构和可用覆盖。

| 对照 | 模型输入 | 验证 |
| --- | --- | --- |
| E001 随机 | 原始交易字段 | 分层随机，验证行数与时间切分一致 |
| E001 时间 | 同样的列和 CPU LightGBM 参数 | 最后约 20% 的交易。边界同一秒的交易留在同一侧 |
| E002 时间 | E001 加一种代理键的严格过去交易数 | 复用 E001 时间切分 |

E001 只用交易表，`TransactionID` 用于对齐，`TransactionDT` 用于分割，二者不进入模型。类别词表只从该次训练侧学习。报告 ROC-AUC、Average Precision、正例率和前缀覆盖。随机与时间验证集不同，AUC 差是描述性比较。时间读数作为本轮主验证。E002 和时间 E001 使用同一批验证交易，所以其增量可直接配对。

E002 使用 `card1 + card2 + addr1`。假设同一代理键在第 10、20、20、30 秒各发生交易，四条历史计数依次是 **0、1、1、3**。同秒行不互相计入。缺任何一个键的交易保留缺失，完整键首次出现才是 0。验证按交易流模拟，后续验证交易可以看到较早验证交易的输入，历史计数不读其标签。后续若要模拟统一批次预测，需要另写信息截止。

## 官方数据与运行

用已经在 Kaggle 网页接受本竞赛规则的账号下载。原始 ZIP、解压出的 CSV、拆分和逐行预测均存放在父仓库忽略的路径。 [竞赛规则](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)

```powershell
kaggle competitions download ieee-fraud-detection -p data/raw/download
python baseline.py --unpack data/raw/download/ieee-fraud-detection.zip
python baseline.py --threads 8
```

需要 Python 3.11、NumPy、Polars、scikit-learn 与 LightGBM。研究用可安装 `python -m pip install -r requirements.txt`。 `python baseline.py --audit-only` 仅读取用于标签、时间、关联和代理键的字段，并写入汇总报告与冻结拆分。完整运行另保存两种切分的逐行预测和三个拟合器。每次运行创建独立本地目录，输出中给出报告位置。

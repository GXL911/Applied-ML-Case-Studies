# IEEE-CIS 高分方案代码走读

这场比赛最值得重做的是**先确定哪些交易可以作为彼此的参照，再让模型看到组内金额、时间和一致性**。我们的 E010 只有锚点同键计数，E005 则在另一把键上加了单列金额偏离。两次的负结果留下了两个还可区分的问题，即组键划分是否有用，以及更完整的组内描述能否改善排序。 [本地 E005](TRANSACTION_DRIFT_RESULTS.md) · [本地 E010](PARALLEL_EXPERIMENT_RESULTS.md)

Kaggle 官方最终 Private AUC 为 FraudSquad **0.945884**，亚军 2 uncles and 3 puppies **0.944210**，第六名 The Zoo **0.942391**，第十名 M5 **0.941750**。下文的作者局部验证与 Public AUC 都按原口径注明。本地 **0.884945** 来自 E006 的三个冻结开发窗。 [Kaggle 最终榜](https://www.kaggle.com/c/ieee-fraud-detection/leaderboard) · [本地验证](ROLLING_PROTOCOL.md)

## 冠军 FraudSquad

### 从标签和两行交易提出假说

赛题的输出单位是交易。Kaggle 收录的冠军复盘转述主办方的说明，拒付交易及之后通过相关账户、邮箱或账单地址关联的部分交易可被标成欺诈。冠军在他们推断的 73,838 个多交易组中发现 129 个组同时有两类标签。这个比例取决于代理组的质量和极不均衡的类别比例。它给出的线索是相邻交易可能共享风险信息，组内的每一笔仍有自己的标签。 [主办方留言](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203#588953) · [Kaggle 收录的冠军复盘](https://www.kaggle.com/solution-write-up-documentation)

设三笔交易的 `card1` 和 `addr1` 一样。第一笔发生在第 20 天，`D1=6`。第二笔在第 43 天，`D1=29`。两笔的 `交易日 − D1` 都是 14。第三笔在第 25 天，`D1=2`，锚点为 23。如果 `D1` 从某个起点累计，前两笔有理由归到一起，第三笔需要单独看。这解释了 Chris 用 `card1 + addr1 + floor(TransactionDT/86400 − D1)` 建粗代理键的由来。分组仍可能混入多张卡，锚点只是证据之一。 [Chris 的原始 XGBoost notebook](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [如何寻找代理键](https://www.kaggle.com/c/ieee-fraud-detection/discussion/111510)

### 粗分组用于输入，精细匹配还用于诊断和后处理

1. **先做基础特征和跨时间筛选。** Chris 的 notebook 先处理金额小数、频数、几种宽键的金额与时间字段聚合。他用缺失结构和相关性减少 `V` 字段，再让单字段模型在首月拟合、末月检验，筛掉方向反转或不稳定的输入。代码对若干 `D` 字段做了相对时间变换，保留原始 `D1` 用于构造锚点，并有选择地删除部分 `D` 字段。我们 E008 删除的是整组 `D1`–`D15`，检验粒度不同。 [筛选及特征代码](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600)
2. **让模型看到组内行为。** Chris 在粗键上计算金额和 `D4/D9/D10/D15` 的均值与标准差、`C/M` 列的均值，以及邮箱、金额小数、`C13`、`V314` 等字段的不同值数，最后从模型输入里移除粗 UID 本身。假设两组历史金额分别为 `20,30,40` 与 `5,30,55`，两组计数和均值相同，金额波动却不同。多个字段的不同值数还可以提示同一个键是否混入了不同交易序列。 [聚合代码](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [RAPIDS 版本](https://www.kaggle.com/code/cdeotte/rapids-feature-engineering-fraud-0-96)
3. **用另一套脚本做更精细的匹配。** Konstantin 的公开版本先建立多个 `交易日 − D` 锚点，再核对候选的 `card1`、`D1` 锚点和 `D3` 回指，结合地址和金额累计列筛冲突。脚本能把记录留在未确认状态。冠军复盘把这种精细 UID 用于探索、已见和未见分层及后处理。Chris 的 XGB 示例把已知训练标签和同精细 UID 的批次预测做均值，并连续应用两种 UID 版本。 [精细 UID 脚本](https://www.kaggle.com/code/kyakovlev/ieee-uid-detection-v6) · [XGBoost 后处理示例](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600)

作者在两个本地切分上分别报告 `0.9363 → 0.9472` 和 `0.9241 → 0.9343`。前者是前 75% 训练、后 25% 验证。后者是前四个月训练、空一月、末月验证。公开代码生成分组统计时先合并训练表和测试表的协变量，早于选取验证行，因此这些本地分数使用了完整批次可见的未标注输入。冠军最终融合了 CatBoost、LightGBM、XGBoost，作者分别报告三个单模 Private AUC 为 `0.9408`、`0.9384`、`0.9324`。此外，公开 XGB 代码的按月 `GroupKFold` 允许用较晚月份训练、在较早月份早停，再把各折用于正式测试预测。应把这个训练集成方式和带空档的向前验证分别理解。 [作者代码与读数](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [冠军合著复盘](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/)

## 亚军 CPMP 的独立路线

CPMP 初期先看 `card1` 等字段在训练与测试的频次分布。在他自己的模型里，用对数频数表示替换原 `card1`，并用四个向前折做重复置换筛选。首折用第 0 月训练、空第 1 月、验证第 2 至 6 月，后续逐渐向前扩展训练。与我们的三个固定 28 天窗相比，亚军还观察了距训练终点更远的验证交易。 [CPMP 原帖](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/2-uncles-and-3-puppies-2nd-solution-cpmp-view)

组队后他在 `交易日 − D1`、买家邮箱域、卡与地址的不同组合上建键。原帖的 `add_gr` 计算整组金额均值、标准差、中位数和交易间隔统计，并保留下一笔金额。间隔统计也会使用后一笔，这要求整批交易预先可见。CPMP 报告 Public AUC 从初期约 **0.942**，组聚合后到 **0.952**，加 UID 目标编码及 `V307` 等相关的交易链后约 **0.9606**。这些是开发过程中的版本读数。原帖没有提供足以复核其目标编码折内时间边界的完整实现。他还报告用同组更早预测均值再训练时，局部验证大幅升高，Public AUC 反而掉了约 0.01。它提醒我们，重复主体让每一层验证的分组和时点更重要。 [CPMP 原帖和聚合函数](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/2-uncles-and-3-puppies-2nd-solution-cpmp-view)

## 第六名与第十名怎么处理同键冲突

- **The Zoo 先拆组，再跨期匹配。** Dmitry 的 notebook 先用 `D1` 锚点、`card1`、`addr1`、`ProductCD` 找候选，然后在训练与测试两侧分别拆成相容的链。用于拆链的信号包括 `D3` 回指、`D2` 单调性，以及作者对 `V306/V308/V307` 分别表示 24 小时、7 天、30 天累计金额的假设。最后在同一粗键下，按子链的金额中位数贪心匹配训练与测试子链。这个匹配需要完整子链，公开 notebook 证明的是这套分组算法。 [The Zoo 身份与排名](https://medium.com/kaggle-blog/from-football-newbies-to-nfl-data-champions-a-winners-interview-with-the-zoo-391793168714) · [Dmitry 的代理键源码](https://www.kaggle.com/code/dott1718/ieee-userid-proxy)
- **M5 同时保留多个粒度。** 从卡加锚点到卡、地址、邮箱加锚点，分别聚合金额、计数和相邻交易差。这个设计允许细键支持不足时还有宽组统计。其公开代码先拼接训练与测试再做多项聚合，部分统计只保留训练有支持且测试出现的键。公开 LightGBM 入口默认使用不打乱的普通 KFold，和向前验证的含义不同。 [第十名原帖](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/m5-10th-solution-and-code) · [聚合源码](https://github.com/jxzly/Kaggle-IEEE-CIS-Fraud-Detection-2019/blob/f6d03f12c454dd8bba818b237f5600ee141954a3/data.py#L172-L292) · [分折源码](https://github.com/jxzly/Kaggle-IEEE-CIS-Fraud-Detection-2019/blob/f6d03f12c454dd8bba818b237f5600ee141954a3/lgb.py#L25-L45)

## 我们的数据里，换键具体改变了什么

在冻结三窗上，用相同的一批完整验证交易比较现有 `card1 + card2 + addr1` 与 Chris 的 `card1 + addr1 + D1 锚点`。只检查空档训练侧是否出现同键，并对命中的验证交易统计其匹配训练组大小。整个检查不读标签。

| 窗口 | 两种键都可算的验证交易 | 现有键训练侧命中 | 锚点键训练侧命中 | 命中组训练交易数中位数，现有键 / 锚点键 |
| --- | ---: | ---: | ---: | ---: |
| W1 | 74,421 | 68,702（92.32%） | 25,762（34.62%） | 50 / 4 |
| W2 | 68,782 | 64,727（94.10%） | 27,204（39.55%） | 70 / 5 |
| W3 | 68,627 | 65,209（95.02%） | 25,224（36.76%） | 81 / 5 |

锚点键生成了细得多的组，同时失去了大量跨空档的训练历史。命中数衡量的是代理键重现，真实持卡人及匹配准确率仍未知。这个结果解释了为何值得让粗键和细键用同一组统计量直接竞争。也能看出 E010 的 86%–89% 特征覆盖中包括次数为零的完整键，不能视作有匹配历史的比例。可复核的方法是用原始交易表按 `TransactionID` 对齐 `splits.parquet`，逐窗按上述两键分组统计空档训练行数，对共同完整的验证行左连接。 [冻结验证](ROLLING_PROTOCOL.md) · [E010 实现与覆盖](../parallel_experiments.py#L71)

## 下一组有辨别力的对照

先保留 E001 的固定三窗与模型。增加一组小型统计，包括次数、距上一笔、金额均值和波动、`C13` 不同值数，并明确区分无历史与真实零波动。用相同统计比较现有宽键和锚点细键，再交叉比较严格过去事件与完整未标注验证批次。两种计算都排除当前行，继续跳过空档。在一张结果表中分别观察整体、`W`、有训练历史与无训练历史组。

若完整批次才有提升，继续解释这一收益来自批次关系。若严格过去也提升，再单独验证粗细两层是否互补。若两种键的相同统计都无收益，先检查同键冲突和历史支持度，再决定是否需要更精细的匹配。精细 UID 的后处理还涉及误合并和标签何时能看到，要用单独对照检验。

后续主对照与消融已经完成。锚点键与完整未标注批次同时使用时，五列统计带来三窗平均 **+0.004274 AUC**。仅加批次次数时平均下降，移除显式次数的四列仍保留大部分改善。 [本地实验结果](PROXY_BEHAVIOR_RESULTS.md)

## 实际提交以后，优先学习哪一部分

Kaggle 官方 CLI 核对的冠军 **Private AUC 是 0.945884**，冠军合著文报告 Public **0.9677**。E014 的对应分数是 **0.930890 / 0.901322**，E017 是 **0.931391 / 0.900856**。E014 与冠军最终 Private 相差 **0.044562**。作者披露的 CatBoost、LightGBM、XGBoost 单模 Private 约为 **0.9408、0.9384、0.9324**。即使参考较接近的 LightGBM，分差也约 **0.0371**。架构、字段和验证流程一起变化，现有数据无法把差值归给某一项处理。 [Kaggle 最终榜](https://www.kaggle.com/c/ieee-fraud-detection/leaderboard) · [冠军复盘](https://www.kaggle.com/solution-write-up-documentation) · [冠军合著文章](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/) · [本地提交](KAGGLE_BATCH_RESULTS.md)

### 新主体也需要组内行为描述

复查正式测试交易的代理键支持，只读取匿名键字段与交易时点。每条完整键测试交易先按训练中是否有同键，再按测试中是否有另一个不同秒的同键交易分组。统计覆盖全部 506,691 条测试交易。

| 代理键 | 训练中出现 | 训练未出现、测试有同键交易 | 完整但两边均无同伴 | 缺键 | 命中训练时对应训练组的中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 宽键 `card1 + addr1` | 414,072 | 17,584 | 9,426 | 65,609 | 116 |
| 原锚点 E014 | 106,624 | 234,522 | 94,986 | 70,559 | 6 |
| 锚点加产品 E017 | 106,442 | 225,275 | 104,415 | 70,559 | 6 |

按 E014，**46.29%** 的正式测试交易没有匹配训练键，却可以用同一测试批次的其他交易构造行为。冻结的五列只衡量次数、间隔、金额均值与波动、`C13` 不同值数。Chris 在其组特征部分加入多类字段的统计，Konstantin 还并用不同宽度的键，在两处分别构造同键整体金额分布和同键同产品的相对金额。E017 是在所有五列上改用同产品键，仍留下一个更窄的实验问题：保留宽参照，再增加少量细参照，效果会怎样？ [Chris 组特征代码](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [Konstantin 特征代码](https://www.kaggle.com/code/kyakovlev/ieee-basic-fe-part-1) · [本地提交模型](../kaggle_batch_submission.py)

### 分组键用于生成特征与传播分数，需要不同的证据

在官方训练数据的重复组中，只看至少有一条欺诈记录的组。宽键有 **2,366 / 2,574** 个组同时含两类标签，E014 有 **1,232 / 2,716（45.36%）**，E017 有 **859 / 2,481（34.62%）**。冠军在报告的精细代理组中给出 **129 / (2,134 + 129)** 这一口径下约 **5.70%**。这些组由各自不同的算法确定，收窄键也会把原本混杂的组拆成单笔。应按组长、支持度、取值冲突和新时期排序复查精细规则。 [冠军标签与分组复盘](https://www.kaggle.com/solution-write-up-documentation) · [精细分组源码](https://www.kaggle.com/code/kyakovlev/ieee-uid-detection-v6)

冠军的公开 XGBoost notebook 把较精细的代理键用于平均同组测试预测及可用的训练标签。作者记录单个 XGBoost 的 Private AUC 从 **0.9324 到 0.9341**。后处理仍应是单独的实验，先评估时间回指是否一致、候选是否唯一，再查看历史标签能否在拟定的截止时点使用。 [XGBoost 后处理](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600)

### 推进次序

1. **先补单模型输入。** 固定 E014 和完整批次，把小型组特征分成两块。其一是同键整体和同键同产品的金额相对位置。其二是 `C14` 波动、`V314/V307` 不同值数等组内一致性。做 E014、各加一块、两块都加的 2×2，同看总体和训练键未见但批次重复的组。E005 的单列、严格过去、不同键下的负结果是这个新对照的参照。 [冠军聚合代码](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [本地 E005](TRANSACTION_DRIFT_RESULTS.md)
2. **再做跨时期筛选。** 保留 E014 及 W0、长批次的配对比较，先检查缺失结构相近的 `V` 小块和少量原始 `D` 字段的时间变换。Chris 在去除冗余 `V` 后，以首月训练、末月评估的单字段模型做筛查，并用全模型复查。原生 `D` 整组删除在本地下降 **0.004604**，可以把下一轮问题缩小到哪些字段适合变换或单独去除。 [作者筛查](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) · [本地 E008](PARALLEL_EXPERIMENT_RESULTS.md)
3. **最后衡量模型互补与精细后处理。** 官方测试上的 E014、E017 分数秩相关为 **0.9805**，两者最高 1% 的 5,066 笔中重合 **4,820** 笔。这个无标签检查描述排序相似度。冠军的三条单模路线分别构造了不同特征，并在已见、未见及不确定组上比较表现，适合在有强一点的不同候选后借鉴。 [冠军分层验证](https://www.kaggle.com/solution-write-up-documentation)

## 可定位的代码与资料缺口

金额参照和组内一致性的 2×2 已实际运行。两个长批次均观察到正的 AUC 交互，E022 在 140 天超过 E014。 [本地分组特征结果](PROXY_GROUP_FEATURES_RESULTS.md)

`D15` 起点和同锚点一致率的 2×2 已运行。短窗的点估计增益在只加交易日的对照中更大，三个 `D15` 候选在两个长窗的整体 AUC 均回落。精细匹配仍可通过固定统计、只换同伴来源的实验单独验证。 [时间表示的结果](D15_ORIGIN_RESULTS.md)

已复用 E014 的五项统计，比较 `D3` 唯一回指链与无链时整块回退。严格链能改善 112 天整体排序，140 天方向反转。112 天的 `W` 中，训练未见但批次内重复的交易与训练已见交易得到明显不同的结果。 [同伴筛选结果](D3_CHAIN_RESULTS.md)

通过 Kaggle CLI 下载并读了作者公开 notebook。下面是下载版本的 SHA-256，便于对照后续版本。作者 Notebook 的指标和解释来自正文与保存输出。亚军的完整目标编码和融合实现、The Zoo 全队最终模型，不在本次能够核查的代码范围。

| 代码 | SHA-256 |
| --- | --- |
| [Chris 的 XGB notebook](https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600) | `9b84b66987aba2d273750d299b871d666370079b58c57e34745c0624b3fa118b` |
| [Chris 的 RAPIDS 版本](https://www.kaggle.com/code/cdeotte/rapids-feature-engineering-fraud-0-96) | `79d72783c32c4bfb4c45ac17abaea8fc02971dbb9c99f75696bd5358838857fd` |
| [Konstantin 的特征 notebook](https://www.kaggle.com/code/kyakovlev/ieee-basic-fe-part-1) | `e01b301b93b80586ea95bb2df2a22ee522ba72f9d7f9f487e6c302b03b640136` |
| [Konstantin 的精细 UID](https://www.kaggle.com/code/kyakovlev/ieee-uid-detection-v6) | `8e0a24269760675709d689978a1308f4e3b064ccb518534b8398f36c1aa957dc` |
| [Dmitry 的代理键 notebook](https://www.kaggle.com/code/dott1718/ieee-userid-proxy) | `a446d6cc94237a40d40c7a5eb44d6f1ff3c8dae21f7190d08f7e975d854f0bad` |

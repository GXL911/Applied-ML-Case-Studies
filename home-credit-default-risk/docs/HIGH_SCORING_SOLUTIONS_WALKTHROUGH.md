# Home Credit 高分方案代码走读

这份走读从 2018 年 Home Credit Default Risk 的原始表出发。先用小例子问基线会把哪种差异压掉，再打开作者的实现或复盘，最后把思路写成能在固定拆分上验证的实验。小表可手算，Python 片段可独立运行。项目已有成绩来自所链接的实验记录，外部成绩来自官方榜单或作者自述。用来教学的实验设计是从原文和代码推导出的对照。 [官方题面与评分](https://www.kaggle.com/competitions/home-credit-default-risk/overview/prizes) · [官方最终榜](https://www.kaggle.com/competitions/home-credit-default-risk/leaderboard) · [三个练习的实际复核](../reports/P7_FINAL_CHECKS.md)

## 1. 第一次打开数据时做什么

拿到题目时，先写下**给哪一行打分、打分时站在哪一天、那一天可见什么，以及第一版模型可能把哪两段历史看成一样。** 在这题中，预测单位是当前申请 `SK_ID_CURR`，时点是该申请的第 0 天，竞赛标签描述之后的付款困难。AUC 衡量随机抽出一对正负样本时，正例分数排得更高的概率，同分计半。几笔旧贷款是输入，一个当前申请只应有一个分数。 [官方数据结构](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [冻结验证协议](VALIDATION_PROTOCOL.md)

| 手上的表 | 一行是什么 | 先找什么键 |
| --- | --- | --- |
| 当前申请 | 一笔当前申请 | `SK_ID_CURR` |
| 旧申请和 bureau | 一笔旧申请或旧贷款 | `SK_ID_PREV` 或 `SK_ID_BUREAU`，以及当前申请归属 |
| POS、信用卡和 bureau 月度表 | 一笔旧贷款或账户的一个月度快照 | 旧贷款键与 `MONTHS_BALANCE` |
| 分期付款 | 已付或未付的分期记录，候选分期键可重复 | 旧贷款键、分期字段、计划日和实际付款日 |

拿一笔当前申请、两笔旧贷款和三条付款记录，在纸上画出关联。如果把两张历史表仅按当前申请 ID 直接连起来，会产生六条组合行。如果题目是「哪笔贷款曾逾期」，就先在旧贷款层关联。若只问各表单独能提供多少信息，则先分别聚合到当前申请，再一对一回接。核对键唯一性、表覆盖、未知状态与观测到的零，以及申请日前的时间过滤。当前数据只有相对时间，也缺少经验证的到达时间和自然人键，这些限制决定了随机分层结果能回答的范围。 [关联规范](DATA_JOIN_CONTRACT.md) · [P1 审计](../reports/audits/P1_FINAL_REVIEW.md)

### 第一版跑到哪里就可以开始做研究

1. 用主表建立能从头重走的基线，保存 `SK_ID_CURR, fold, prediction`。用同一套验证拆分比较常数、逻辑回归和树模型，确认 AUC 与提交排序都能核对。
2. 只接一张历史表，先做计数、状态比例和几项最易理解的金额及日期统计。确认每个当前申请恰有一行，从配对折外预测看增量。
3. 挑一组这个表示压在一起的历史。先手算新特征能否区分它们，再以固定模型、折、样本和历史过滤做一项增量实验。

这条路在本项目留下了完整的量级参照。主表 E003 的开发 AUC 是 **0.756122**，加主表比率的 E004A 是 **0.764688**，六类历史合并的 E011 是 **0.783069**，加近期窗口的 E015 是 **0.785220**。这些数字回答的是固定开发拆分下每一步的增量。每类历史单独加入的效果仍可能重叠。 [主表基线](../reports/audits/P2_BASELINE_REVIEW.md) · [主表比率](../reports/audits/P3A_APPLICATION_REVIEW.md) · [历史表对照](../reports/audits/P3B_RELATIONAL_REVIEW.md) · [近期窗口](../reports/audits/P3C_TEMPORAL_REVIEW.md)

## 2. Neptune 与冠军 Ryan 如何选时钟和聚合

Neptune 的六版记录把起步过程留了下来。第一版是 LightGBM 加基础特征，第二版探索分组统计和其他算法，随后回到 LightGBM，逐版改进分组和动态特征，第六版才组合不同特征与模型。Bojan 的个人复盘也写到，他先有自己的方案，后来跑了 Neptune，看到两路预测混合后表现不错，再和 Olivier 拆解公开特征流程。今天从头做，可以先建立自己的参照，把公开方案当成一个能暴露差异的第二套表示，再逐项验证其中哪些改动有增量。 [Neptune 六版记录](https://github.com/minerva-ml/open-solution-home-credit#learn-about-our-solutions) · [Bojan 个人复盘](https://www.kaggle.com/c/home-credit-default-risk/discussion/64480)

### 从两组付款开始推

假设同一个申请人在最近 30 天内只发生一条实际付款，最近五条中还包括更早的四条。以日历天为界，回答的是「这一段时间发生了什么」。以记录条数为界，回答的是「最近几次行为是什么样」。两种口径会改变付款稀疏者的覆盖。如果固定同五条、只把其中最后两条和前几条的平均滞后作差，才是在同一批记录里检验行为是否变坏。

时间字段也可以换。某期计划在第 −40 天还，实际在第 −10 天付。它进入近 30 天实际付款窗口，同时落在近 30 天计划还款窗口之外。若实际付款在第 +4 天，在第 0 天已知的计划和之后才发生的付款要分开。我们当前实验先要求计划日和实际付款日均早于第 0 天，再按所选时钟筛记录。项目另审计出 **640,905** 个候选分期键对应多行，所以最近五条记录、最近五期和最近五次结清要有各自定义。 [分期粒度审计](../reports/audits/P1_2_1_INSTALLMENTS_GRAIN_DIAGNOSTIC.md) · [本地历史过滤](../src/hcdr/relational_features.py)

### 沿着原代码找含义

| 原代码或复盘 | 实际操作 | 怎样读出边界 |
| --- | --- | --- |
| Neptune 分期的 `last_k_installment_features` | 先计算实际日减计划日的滞后，把 `DAYS_INSTALMENT > -period` 当有限窗口。 | 函数名有 `last_k`，这里的 `period` 是日历天数。 [固定版本](https://github.com/minerva-ml/open-solution-home-credit/blob/0a0a92268974b2cd050ac9ecbf264111036034d7/src/feature_extraction.py#L951-L1015) |
| Neptune 的 POS 窗口、趋势和最近贷款 | 窗口用 `MONTHS_BALANCE`。趋势先从近向远排序，再以行序号拟合线性斜率。最近贷款分支先找申请人最新月份出现的贷款，再取这些贷款的历史。 | 同月有多条记录时，序号斜率仍按多行计算。需要按月解释变化时，应先确定同月去重或汇总规则。 [固定版本](https://github.com/minerva-ml/open-solution-home-credit/blob/0a0a92268974b2cd050ac9ecbf264111036034d7/src/feature_extraction.py#L718-L782) · [斜率函数](https://github.com/minerva-ml/open-solution-home-credit/blob/0a0a92268974b2cd050ac9ecbf264111036034d7/src/feature_extraction.py#L1086-L1096) |
| Neptune 的短历史／长历史 | 对同一统计量计算短窗／长窗，用相对变化表达最近的异常程度。 | Wiki 里的版本用 `safe_div`，固定仓库版本中相应函数直接除。抄写时要检查零、缺失和无穷值。 [Wiki 示例](https://github.com/minerva-ml/open-solution-home-credit/wiki/LightGBM-clean-dynamic-features) · [固定版本](https://github.com/minerva-ml/open-solution-home-credit/blob/0a0a92268974b2cd050ac9ecbf264111036034d7/src/feature_extraction.py#L1099-L1111) |
| 冠军 Ryan 与 Yang 的复盘 | Ryan 先做普通聚合，再比较最近几次、早期分期、计划日窗口与旧申请滞后。Yang 另试时间加权和收入、金额、还款的组合。 | 复盘给出候选取法。具体的加入顺序、效果和完整实现以作者披露的部分为限。 [冠军技术复盘](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821) |

**从零怎样试。** 固定原模型为基准，在同一批审核过的分期行上比较加日历窗和加最近五条。两个新增方案使用同种汇总，报告各自的覆盖和共同覆盖组。要检验顺序，再固定最近五条，只加尾部恶化量。要检验历史水平，还可用互不重叠的近窗与更早窗口，避免全历史包含近窗而产生机械关联。计算短窗／长窗比值时，若长窗统计量为零，保留比值不可用的状态。

项目实际在 E021 上添加最近五条汇总得到 **+0.000062**，再加同五条内的顺序得到 **+0.000099**，组合配对区间跨零。这个读数支持继续用 E021 做基准，也给下一个特征组留下了时间和覆盖的参考。 [付款顺序的 2×3 对照](../reports/audits/ACTIVE_PAYMENT_REVIEW_20261128T171858172219Z.md) · [本地实验入口](../src/hcdr/run_installment_recency.py) · [Neptune 六版路线](https://github.com/minerva-ml/open-solution-home-credit#learn-about-our-solutions)

## 3. 第 7 名 Aguiar 先看每笔贷款，再汇总给申请

假设甲有一笔旧贷款的 9 条正常月记录，另一笔有 1 条逾期记录。逐行逾期率是 **10%**，贷款等权的平均逾期率是 **50%**，最差贷款的逾期率是 **100%**。三种统计分别问记录频率、每笔贷款的平均状况和最差一笔的状况。先选清楚要表达哪一个。

Aguiar 的公开仓库是第 7 名团队的一个基模型组件。POS 先保留直接按申请聚合的一路，再按 `SK_ID_PREV` 汇总贷款，计算剩余期数及其占总期数比例，最后按 `SK_ID_CURR` 求和。信用卡函数按卡对应的旧贷款取最大 `MONTHS_BALANCE` 的一条记录，再对这些末月余额取申请级均值和最大值。旧申请函数还将「已批准、`DAYS_LAST_DUE` 为 365243」当作用于这个分支的活动筛选条件，按贷款键接上累计实付，算还款比例，然后汇总给申请。这里的哨兵值是作者的表内规则，移植前要审计它与 POS 活动状态、真实结清的对应。 [仓库说明](https://github.com/js-aguiar/home-credit-default-competition/blob/d846e3f2477c0bf466128ab18db1971f85eb2c91/README.md) · [POS 代码](https://github.com/js-aguiar/home-credit-default-competition/blob/d846e3f2477c0bf466128ab18db1971f85eb2c91/pipeline/previous_balance_pipeline.py#L26-L50) · [信用卡代码](https://github.com/js-aguiar/home-credit-default-competition/blob/d846e3f2477c0bf466128ab18db1971f85eb2c91/pipeline/previous_balance_pipeline.py#L138-L157) · [旧申请与分期代码](https://github.com/js-aguiar/home-credit-default-competition/blob/d846e3f2477c0bf466128ab18db1971f85eb2c91/pipeline/previous_pipeline.py#L36-L68)

### “每列最后一个值”和“最后一整行”有什么差别

| 月份 | 状态 | 计划总期数 | 剩余期数 |
| ---: | --- | ---: | ---: |
| −2 | Active | 12 | 3 |
| −1 | Active | 10 | 缺失 |

Aguiar 对两个数值列分别调用 `.last()`。pandas 默认跳过该列的空值，例子里会算出 `3 / 10`，这两项取自不同月份。E039 先确定每笔贷款唯一的最近历史快照，再在**同一行**读取月份、Active 状态和剩余期数。表中这一笔因为最近一行的剩余期数缺失，无法形成 E039 的合格剩余期数。若研究目标允许回用上月值，那是一项需要单测的缺失处理规则。 [pandas 方法定义](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.api.typing.DataFrameGroupBy.last.html) · [E039 构建逻辑](../src/hcdr/run_pos_obligations.py#L64-L94)

**从零怎样试。** 先构造两位历史汇总一样的人，其中一位结清了原来剩 5 期的贷款，另一位结清了原来剩 2 期的贷款。先按贷款取末次状态可区分两人。随后固定合格快照，分别加贷款数和快照年龄、剩余期数合计和最大值、逾期标记。实际 E038 的前两列相对 E030 五折都降，E039 的四列组合相对 E030 五折都升，开发配对增量 **+0.001152**，Private 增量 **+0.00223**。收尾补做的 E041 只向 E030 加两个剩余期数特征，点估计 **+0.000661**，区间跨零。Aguiar 提供了相近表示的先例，E039 提供了本项目快照口径和控制条件下的增量证据。 [本地构造样本和线上对照](../reports/audits/POS_OBLIGATIONS_REVIEW_20261128T193511692950Z.md) · [补齐的四格](../reports/P7_FINAL_CHECKS.md)

## 4. 第 8 名与第 5 名按月对齐不同历史记录

第 8 名作者从征信报告里的跨卡授信汇总得到启发，在信用卡、POS、付款和 bureau 月度数据里按申请人和时间归并，再做统计。他同期还做了逾期天数分桶和合并后的缺失填零，因此他报告的单模开发 AUC 从约 **0.794x** 到 **0.797x** 对应这一轮的多项改动。第 5 名进一步把来自不同历史表的特征排到同一个按月网格上，用卷积和循环网络建模邻月和跨源关系。两条路线共同依赖时间对齐。本节同月峰值是受两篇原文启发的最小教学实验。 [第 8 名原帖](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/8th-solution-overview) · [第 5 名原帖](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/krak-w-lublin-i-zhabinka-overview-of-the-5th-solut) · [第 5 名作者团队复盘](https://deepsense.ai/blog/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)

| 申请 | 卡 | 第 −2 月余额 | 第 −1 月余额 |
| --- | --- | ---: | ---: |
| 甲 | 1 | 800 | 0 |
| 甲 | 2 | 800 | 0 |
| 乙 | 1 | 800 | 0 |
| 乙 | 2 | 0 | 800 |

两人的行级总和都是 1,600，行均值都是 400，每张卡的历史最大值也都是 800。甲的单月总额峰值是 **1,600**，乙是 **800**。前一节按贷款挑记录可以表达一笔贷款的状态，这一节按月份合计表达多笔贷款同时产生的敞口。这里的零是表里观测到的零。

```python
from collections import defaultdict


def monthly_peak(rows):
    totals = defaultdict(int)
    for month, balance in rows:
        totals[month] += balance
    return max(totals.values())


applicant_a = [(-2, 800), (-1, 0), (-2, 800), (-1, 0)]
applicant_b = [(-2, 800), (-1, 0), (-2, 0), (-1, 800)]
assert sum(balance for _, balance in applicant_a) == 1600
assert sum(balance for _, balance in applicant_b) == 1600
assert monthly_peak(applicant_a) == 1600
assert monthly_peak(applicant_b) == 800
```

**从零怎样试。** 只选 `credit_card_balance`，限定同一窗口，先检查 `(SK_ID_CURR, SK_ID_PREV, MONTHS_BALANCE)` 的重复和余额有效性。用同一批合格快照做三个臂。基线只加可观测的卡数与月份数，第二臂加单张卡余额峰值，第三臂再加同月余额合计峰值。在有多张卡的人群里，分别报告有同月重叠与无观测重叠的结果，并核对卡数与月份数的分布。跨源前要检查时间粒度、指标单位与记录捕获。余额是截面存量，付款是期间流量，两者应分列计算。 [官方表粒度](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [本地表级聚合](../src/hcdr/relational_features.py)

## 5. 第 5、17 名与冠军 Olivier 怎样给旧记录打分

从看原始行开始。两位申请人各有一笔较近和一笔较远的贷款。两人逾期总额、余额和贷款年龄的统计完全相同，区别只在于逾期落在哪一笔贷款上。可以先手写「较近贷款上的逾期金额」。如果研究问题扩展到金额、年龄、产品、逾期共同出现时的组合，就可以训练一个小模型，在聚合前替每条贷款行打分。

第 5 名复盘的做法是把当前申请标签关联到所属历史行，用这类行作训练样本，再把行分数的均值、最大值等回接当前申请。作者在多张表报告增益，对 `bureau_balance` 报告下降。第 8 名也使用了单表折外分数。冠军 Olivier 报告自己对 bureau 和旧申请做过类似尝试，收益未达预期。季军的赛后材料可作为同方向的延伸阅读，下面的实现判断以能逐格核对的第 17 名 notebook 为准。 [第 5 名复盘](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/krak-w-lublin-i-zhabinka-overview-of-the-5th-solut) · [第 8 名复盘](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/8th-solution-overview) · [Olivier 的对照](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821) · [季军作者演讲](https://www.youtube.com/watch?v=H4sl3iMTCns)

### 第 17 名代码里真正经过了哪些步骤

1. `prev-training.ipynb` 把 POS、分期付款等先聚合到旧贷款，合入旧申请。 `buro-training.ipynb` 把 bureau 月度记录归到 bureau 贷款，再合入 bureau。
2. 两份 notebook 都将当前申请的同一个 `TARGET` 映射给它的多条历史行。拟合时排除 ID，以历史行的字段建 LightGBM。
3. 得到行分数后，分别计算按当前申请的均值、最大值、求和、方差，还加入最近两年的行分数和及最近贷款分数。求和同时受贷款数影响，均值更接近每笔平均风险。
4. 两份公开 notebook 都在行矩阵上调用 `StratifiedKFold.split(train_x, train_y)`。拿同一当前申请两笔旧贷款手算，一笔可以进入训练、一笔可以进入验证。即使模型不读取 ID，同一个申请的标签和相关行为仍可能出现在两侧。公开代码显示的是这种划分条件，本地评分受它影响多少需要另跑对照。

[第 17 名原帖](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/qchemdog-17th-place-mini-writeup) · [固定旧申请 notebook](https://github.com/NoxMoon/home-credit-default-risk/blob/38abc2be6de874c0131bbda426e6626b058ba1ce/notebooks/prev-training.ipynb) · [固定 bureau notebook](https://github.com/NoxMoon/home-credit-default-risk/blob/38abc2be6de874c0131bbda426e6626b058ba1ce/notebooks/buro-training.ipynb)

### 用外层第 0 折手算一次隔离

| 要给谁生成行分数 | 行模型能用哪些申请的标签 |
| --- | --- |
| 外层验证折 0 的申请 | 折 1、2、3、4 |
| 外层训练部分中，属于折 1 的申请 | 折 2、3、4 |
| 外层训练部分中，属于折 2 的申请 | 折 1、3、4 |

后两行生成主模型的训练字段。它们同时排除自己的折和外层验证折。这样外层验证标签既进不了验证字段，也进不了主模型的训练字段。一位申请人有 20 笔旧贷款、另一位只有 1 笔时，直接按行等权将让前者在辅助训练占 20 倍权重。项目给每位申请人相同总权重，再聚合回申请。输出的行分数表示「根据这笔旧记录估当前申请标签」，没有旧贷款本身的真实违约标签。 [本地嵌套协议](BUREAU_ROW_EXPERIMENT.md) · [本地行模型实现](../src/hcdr/run_bureau_row.py)

**从零怎样试。** 限定一张表。固定基线和原始字段，先试一个能说清含义的手写联合统计，再试申请隔离的行均分。两条路线回答的是「人工指定关系已经够用吗」与「模型学习联合关系还有多少额外信息」。先查有资格参与的申请数和贷款数分布，再看整体配对 AUC。多贷款组和一笔贷款组用于定位原本的关系保留差异。本地已经对 E030 做了学习分支。均分的整体增量 **+0.000346**，区间跨零。基于多贷款观察追加的门控变体整体 **+0.000060**。这两个读数给出了继续扩大该 bureau 分支的证据强度。 [本地 E035–E037 结果](../reports/audits/BUREAU_ROW_REVIEW_20261128T192442579792Z.md)

## 6. 亚军与第 10 名如何从旧申请学习贷款期限

本金 1,200，每月还 100，手里缺期限。如果是 12 期，无额外费用时总还款恰为 1,200。如果是 18 期，总还款为 1,800。两个输入相同，期限不同，隐含融资成本也不同。问清这个缺口以后，才有理由去旧申请表找 `CNT_PAYMENT`。

- **亚军 Yuya。** 用旧申请的实际期数作辅助标签，预测缺少期数的当前申请，再按等额月供假设推算利率。他报告旧申请的利率时间曲线在训练侧与测试侧约有 **150–200 天**的相位差，并提出时间划分解释。这是作者的诊断和假说。相对日期或 ID 的相关性，还不足以在本地恢复可信的绝对时间轴。作者也讨论过利率同时带有风险、市场和时间信息的可能性。 [Yuya 原帖](https://www.kaggle.com/c/home-credit-default-risk/discussion/64784) · [亚军团队复盘](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/ikiri-ds-2nd-place-solution-team-ikiri-ds)
- **第 10 名 FuLin。** 原帖给出了三个期限模型输入，贷款本金 `P`、年金 `A` 和 `P/A`。得到预测期限 `n` 后，计算总利息近似 `n*A - P`、相对本金的总利息份额和近似年利率 `24*(n*A - P)/(P*(n+1))`。他报告期限 RMSE 约 **2.78 期**，这组利率相关字段使其开发 AUC 约提高 **0.0006**。这个公式依赖还款周期等假设，能作为比赛表示来检验。实际合同费率还涉及费用及还款细节。 [FuLin 原帖与代码片段](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/best-friend-forever-cv-10th-place-writeup)
- **亚军 Onodera 的独立特征路线。** 他公开了多表年度窗口以及首末旧申请。打开 `py/109_first.py` 可看到按申请 ID 排序，组内按 `DAYS_DECISION` 降序，再保留组内最后一行。对日期均有效的组，这取到最早的旧申请。理解公开仓库时，先把这条确定性的历史选择与 Yuya 的期限辅助任务分别追到其来源。 [Onodera 仓库说明](https://github.com/KazukiOnodera/Home-Credit-Default-Risk/blob/41eb0c0679dbf6cc156f8d3e699b40be731d6e9a/README.md) · [最早旧申请代码](https://github.com/KazukiOnodera/Home-Credit-Default-Risk/blob/41eb0c0679dbf6cc156f8d3e699b40be731d6e9a/py/109_first.py#L19-L32)

**从零怎样试。** 先给共享字段做数据合同，确认新旧两表的金额、年金含义和单位一致。辅助任务只用付款期数有意义的合同。先比较产品内常用期数、由 `P/A` 单变量形成的基线与模型，按申请隔离验证，并看产品覆盖、时期和期数分布。再冻结期限模型，对当前申请风险做 `原模型 → 加期限 → 再加融资成本近似` 三臂对照，保持产品字段与其他输入完全一致。这里有两个可区分的竞争解释。产品和金额组成变化本身改善排序，或者估算融资成本在相同产品、期限口径下还能改善排序。项目 E028–E032 在旧申请金额方向与幅度上没有取得明确增量，因此这条新路线要保留产品内对照。 [本地旧申请研究](../reports/audits/PREVIOUS_APPROVAL_REVIEW_20261128T174700778925Z.md)

## 7. 第 10 名与 Wei Wu 如何处理强字段缺失

第 10 名 Chad 用其他输入预测 `EXT_SOURCE_1` 和 `EXT_SOURCE_3`，将辅助预测给风险模型。作者报告团队成员的开发分有所改善。Wei Wu 从另一端出发，训练去掉外部分数及其衍生字段的一条模型。作者报告这条模型单独较弱，与原先的模型按 30% 权重融合后，Private 从约 **0.796** 到 **0.79824**。他用 Public 试出的这个权重，也记录了开发折外优化偏好的 9%。这组对照表明分布变化值得查，两个权重需要保留各自的来源。 [第 10 名原帖](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/best-friend-forever-cv-10th-place-writeup) · [Wei Wu 复盘](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/wei-wu-reflections-from-the-biggest-fall-on-leader)

**从零怎样试。** 设两位申请人外部分数都缺失，但一位有足量旧贷款历史，另一位只有新申请表。先问补分模型究竟能恢复什么，再问行为模型是否能改善外部分数缺失处的排序。三个候选可以使用同一组冻结折比较。

| 改动 | 要看的证据 |
| --- | --- |
| 原始分数及缺失指示保留 | 分数齐全组、缺失组、跨组正负例的排序基准 |
| 在此基础上加折内学到的补分 | 已观测分数的遮盖验证，以及自然缺失人群的风险排序增量 |
| 用固定权重与不使用外部分数衍生字段的模型融合 | 同一组成压力下，原模型错排的哪些对得到纠正 |

遮盖验证要按自然缺失相关的产品、来源和覆盖做分层。自然缺失组的真实外部分数未知，遮盖误差只衡量所用遮盖机制下的恢复能力。本地月度征信历史覆盖从开发的 **29.93%** 到测试的 **86.68%**。已有压力方案按月度征信覆盖、`EXT_SOURCE_1` 缺失、产品组成重加权，用相同的开发标签检查组内与跨组配对排序。它给出组成变化时的敏感度。实际测试组内的风险关系需要另外的标签或评分证据。 [压力协议](DOMAIN_SENSITIVITY.md) · [本地错排分解](../reports/audits/PIPELINE_BOTTLENECK_REVIEW_20261128T185439446210Z.md)

## 8. 冠军 Bojan 与第 10 名如何筛选候选特征

同一组贷款可以按产品、活动状态、时间窗、最近比例和不同统计量展开。第 10 名 Kingy Chiu 的 `bureau.py` 就把活动、关闭、信用卡和已出售状态划成子表，再由 `divided_statistic` 以日期阈值筛出不同窗口。另有按组长度比例取头尾的工具。读代码时可以把特征名拆成「对象、状态、时钟、窗口、统计量」，便于辨认两个特征究竟差在哪。 [子表与窗口配置](https://github.com/kingychiu/Kaggle-Home-Credit-Default-Risk/blob/6c7c6059705dd384885baaecb4e3113c7bfedfef/bureau.py#L72-L110) · [时间切分实现](https://github.com/kingychiu/Kaggle-Home-Credit-Default-Risk/blob/6c7c6059705dd384885baaecb4e3113c7bfedfef/utils.py#L383-L410) · [比例取头尾实现](https://github.com/kingychiu/Kaggle-Home-Credit-Default-Risk/blob/6c7c6059705dd384885baaecb4e3113c7bfedfef/utils.py#L131-L145)

**Bojan 问的是候选有没有条件增量。** 先用频数编码处理类别，利用 Ridge 快速评估。每加入一个候选就重拟合，看和当时已选列放在一起后 AUC 是否变好。他报告由 1,600 多列减到约 240 列，后来加入 Olivier 的新输入扩至 287 列。这种前向筛选依赖候选顺序。若只有两列同时出现才有用，逐列搜索可能错过，可按有共同来源和业务含义的小组比较。用简单模型筛出的名单还要回到最终树模型核验。 [Bojan 技术说明](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821) · [个人参赛复盘](https://www.kaggle.com/c/home-credit-default-risk/discussion/64480)

**Olivier 与第 10 名还问，噪声标签也会给这列很高的重要度吗？** 标签置换保留特征矩阵，反复打乱标签并重新拟合同类模型，为每列得到一个噪声重要度分布。第 10 名公开的 `selection.py` 对增益和分裂次数分别取噪声分布的第 75 百分位，用真实重要度相对它计算评分。这个分值用来排候选优先级。相关列可能替代彼此，重要度也受模型、编码和样本影响。代码还包含基于标签的类别编码。在本地实现时，应从原始折内数据重做编码和置换，并检查标签打乱后仍按预期位置绑定，外折只用于最终核对。 [Olivier notebook](https://www.kaggle.com/code/ogrellier/feature-selection-with-null-importances) · [第 10 名固定实现](https://github.com/kingychiu/Kaggle-Home-Credit-Default-Risk/blob/6c7c6059705dd384885baaecb4e3113c7bfedfef/selection.py#L96-L147) · [该实现的标签编码](https://github.com/kingychiu/Kaggle-Home-Credit-Default-Risk/blob/6c7c6059705dd384885baaecb4e3113c7bfedfef/selection.py#L20-L43) · [标签置换论文](https://doi.org/10.1093/bioinformatics/btq134)

**从零怎样试。** 只有十几列候选时，直接按业务组加删并保存配对预测。到了几百或几千列，再挑一种便宜的筛选器控制拟合成本。用训练折筛选，在未参与筛选的验证折比较固定列组或固定筛选流程。每轮同时记录特征列数、拟合时间和验证增量，这样可以解释筛选真正节省了什么。第 10 名作者报告使用 Olivier 的筛选脚本之后，其最佳单模 Private 从 0.80048 到 0.80207。这是两个时期候选的分数，单靠复盘无法把差值全部归给筛选。 [第 10 名特征筛选复盘](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/best-friend-forever-cv-10th-place-writeup)

## 9. 第 8 名与冠军怎样验证模型互补和分数合成

冠军报告，Yang 的一个基模型已达 **Private 0.802x**，团队前三个基模型的简单平均已足以夺冠，最终方案还做了多层堆叠。我们可以从很小的实验学到同一件事。先检查两个模型是否对**不同的正负例对**作出正确排序，再问怎样合成它们的分数。第 8 名作者在融合前把各基模型的分数转换成排名百分位。这个操作解决的是同一排序用不同数值尺度表达时，直接相加会给较大分差更多权重的问题。 [冠军技术复盘](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821) · [第 8 名融合说明](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/8th-solution-overview)

| 申请 | 模型一分数 | 模型二分数 | 分数等权平均 | 两路排名百分位等权平均 |
| --- | ---: | ---: | ---: | ---: |
| A | 0.95 | 0.10 | 0.525 | 0.625 |
| B | 0.60 | 0.35 | 0.475 | 0.875 |
| C | 0.59 | 0.34 | 0.465 | 0.625 |
| D | 0.58 | 0.33 | 0.455 | 0.375 |

每个模型的分数换成保序且保留同分的排名后，单模 AUC 相同。融合后 A 与 B 的顺序交换了。对这四行，先手算排序，再把样例换成有并列分数的情形，确认并列样本取平均秩。是否改善 AUC 要看标签及配对验证结果。

```python
from statistics import mean


def percentile_ranks(scores):
    return [
        (sum(other < score for other in scores)
         + (sum(other == score for other in scores) + 1) / 2) / len(scores)
        for score in scores
    ]


model_one = [0.95, 0.60, 0.59, 0.58]
model_two = [0.10, 0.35, 0.34, 0.33]
raw = [mean(pair) for pair in zip(model_one, model_two, strict=True)]
ranked = [
    mean(pair)
    for pair in zip(percentile_ranks(model_one), percentile_ranks(model_two), strict=True)
]
assert raw[0] > raw[1]
assert ranked[0] < ranked[1]
assert percentile_ranks([1, 1, 3, 3]) == [0.375, 0.375, 0.875, 0.875]
```

**从零怎样试。** 用同一批已对齐的 OOF 固定两条模型和同一个权重，比较分数平均与百分位平均。提前定好计算百分位的参考样本，记录整体与逐折配对读数。若训练堆叠器，其学习权重、早停和特征变换也要留出隔离的检验数据。我们已有的固定两模型融合使 E030 的 Private 从 **0.78941** 到 **0.79095**。固定第三路后开发提升，Private 微降至 **0.79085**。E039 单模随后达到 **0.79164**。这个顺序留下了强单模和融合各自能贡献多少的实际对照。 [本地两模型与三模型对照](../reports/P7_E039_CLOSEOUT.md) · [固定融合协议](THIRD_MODEL_BLEND_PROTOCOL.md)

## 10. 自己做下一场时怎样推进

| 当前能回答的问题 | 最先做的事 | 进入下一步的证据 |
| --- | --- | --- |
| 一行预测什么，何时可见？ | 画主键和时间轴，手算一个有未来付款的例子。 | 每个申请一行，过滤与重复规则能解释。 |
| 主表学到了什么？ | 冻结拆分、拟合主表模型、保存逐行折外预测。 | 预测能与标签和折严格对齐。能重算 AUC。 |
| 加历史是加哪种信息？ | 只加一张表及少量列，保留覆盖指示。 | 可解释的单表增量和覆盖范围。 |
| 还有什么被压成一样？ | 挑两段旧模型看成一样的历史，换一个时钟、分组键或字段关系。 | 小例子证明新特征可以区分。固定五折证明这种区别有多大排序价值。 |
| 负结果说明什么？ | 查共同覆盖、组内和跨组排序。区分整体弱、只在一组有线索、或者折间不稳。 | 能写清保留哪个基线，以及哪条竞争解释还缺一个对照。 |
| 何时扩大模型？ | 学习型分支先只用一张表。融合先固定两个候选。 | 在相同样本与口径下，现有手工表示或单模确实还有可检验的缺口。 |

可以用 E039 的对照练习写一份五行实验记录。

1. **现象。** 两人的旧 POS 汇总、现有活跃贷款数和快照新旧相同，一人剩 2 期，一人剩 5 期。
2. **竞争解释。** 模型需要的可能只是有无近期活跃历史，也可能是还款进度。
3. **基线。** 冻结 E030、同组五折、历史过滤与模型配置。
4. **唯一改动。** 在 E038 已有计数与快照年龄的背景上，添加剩余期数合计与最大值。
5. **判断条件。** 看配对增量、逐折方向和覆盖压力。已完成的 E039 组合在开发与 Private 都提高。要判断两列能否单独成立，就在 E030 背景补同一组期数字段。 [POS 预登记](POS_OBLIGATIONS_EXPERIMENT.md) · [已有结果和缺失的一格](../reports/P7_E039_CLOSEOUT.md)

### 三个读代码时可以先自己回答的问题

1. **时间。** 第 −40 天计划、第 −10 天实际付款的记录，在哪个 30 天窗口里？如果将另一个事件的实际日改成 +4，站在申请日又知道什么？
2. **粒度。** 两个有相同卡余额分布的申请人，怎样构造同月峰值不同的历史？该实验怎样控制多卡人数和观察月份数？
3. **验证。** 两条旧贷款共享一个当前申请标签，如果一条在训练、一条在验证，折外隔离的是哪种单位？怎样构造外层第 0 折中的训练字段？

<details>
<summary>核对答案</summary>

1. 第一条进入实际付款日窗口，落在计划日窗口之外。+4 天的付款在第 0 天尚未发生，可以使用当时可见的计划信息，最终实际付款日留给未来。
2. 固定每张卡两个月的快照和数值分布，将两笔余额放在同一个月或错开，得到 1,600 与 800。模型对照先加入相同的覆盖字段，再比较单笔峰值和同期峰值。
3. 历史行分开了，申请未隔离。每行跟随其所属申请。给外层训练的折 1 生成字段时，行模型同时排除折 0 与折 1。

</details>

读作者代码时，把「我看到了哪一行实现」「该实现保留了什么差异」「我手上的基线是否已经有这类信息」各写一句。项目随后把三个练习落实到真实记录，并用冻结五折补齐单独的 POS 剩余期数和同期聚合对照。 [最终复核与三个练习](../reports/P7_FINAL_CHECKS.md) · [从题面到 E039](FROM_PROBLEM_TO_E039.md) · [项目实验规范](EXPERIMENT_PROTOCOL.md)

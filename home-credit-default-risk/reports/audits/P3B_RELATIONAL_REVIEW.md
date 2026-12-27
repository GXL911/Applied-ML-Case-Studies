# P3B final review — direct relational history

Date: 2026-11-25. Run 20261125T124536550615Z, code e2a62573a167e70f7e2e3ceea7f11f521588c4e8.
Uploaded JSON SHA-256 d22c6b04b7244c450000710a039f9bb369e34077bb5f3fce3f540d99e0c80a23.
OOF SHA-256 (operator-reported) 28013dde71ba49e88c7fa864cdb0c01b0bf6de7d9be870d1a1919c0a77daf6aa.
47 local tests and Ruff passed. HCDR-VAL-v1.0: 246008 development / 19860 positives, 61503 locked holdout; P3A control metrics replayed locally. No holdout evaluation or test predictions. Reviewer independently parsed entire JSON, reconciled 35 folds and 256 subgroup records: population/class counts, fold AUC mean/SD, positive fold counts, all metric deltas and weighted fold/subgroup loss/Brier. Six block profiles/105 names and missing-count bounds, eligible subgroup counts and raw-coverage losses reconciled. Pooled AUC/AP not independently reconstructible from aggregates; local OOF/raw data not supplied.

| Experiment | Features | OOF AUC | AP | Log loss | Brier | AUC delta | Positive folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| E004A |128|.764688257|.250373482|.244353406|.067480620|0|--|
| E005 |149|.769429152|.257496135|.242861758|.067161045|+.004740895|5|
| E006 |138|.765009099|.251149174|.244204982|.067441658|+.000320843|3|
| E007 |150|.770402936|.256892969|.242663291|.067141725|+.005714680|5|
| E008 |147|.772224655|.259528606|.242055232|.067015999|+.007536398|5|
| E009 |150|.767350574|.252971524|.243628670|.067344551|+.002662317|5|
| E010 |139|.772207916|.258553604|.242169363|.067063172|+.007519660|5|
| E011 |233|.783069442|.274855267|.238514000|.066239865|+.018381186|5|

E011 fold deltas +.016414943/+.020940403/+.019111016/+.017764622/+.017716517; improves all 32 overlapping subgroup AUCs. Selected deltas: no bureau +.029181959; card present +.022945084; revolving +.022047199; installments orphan +.014946390; card orphan +.008942560. Card standalone eligible subgroup +.010758418 despite overall +.002662317. BB standalone eligible subgroup -.000888121; do not assume conditional uselessness. Sum standalone AUC gains .028494793 vs joint .018381186; not a causal redundancy estimate. Joint gain not additive. No statistical equivalence, production PIT, or test-domain claims.

| Block | Eligible rows | Eligible applications | New features | Lost all eligible history |
|---|---:|---:|---:|---:|
| BUR |1171542|210794|21|14|
| BB |11469559|73633|10|not measured|
| PREV |1130941|232803|22|0|
| POS |6835072|231509|19|0|
| CARD |2581574|69509|22|0|
| INST |9268425|233283|11|7|

Elapsed 850.721s, block build 2.3614s, peak RSS 3.755 GiB. P3B accepted for within-labelled development research; E011 champion and control. Preserve E004A and individual-source evidence. No monetary installment sums or dedup, no confirmed absolute-time arrival. Next P3C compact-source and representation batch; relaxed BUR/BB is diagnostic only and cannot be promoted on development AUC alone. No final model selection, no holdout use, no test predictions. Domain-score stress and paired uncertainty pending.

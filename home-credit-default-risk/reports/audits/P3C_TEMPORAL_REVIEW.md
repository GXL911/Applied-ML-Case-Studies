# P3C final review — temporal representation

Date: 2026-11-25. Run 20261125T131148990162Z, commit 3b5fc154dc9363cc595d933e658804a68dcc3a0c (before GPU migration).
Report SHA-256 3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d.
OOF SHA-256 (reported) e50fcd10358d519e2804c840a265b20cb55efacdef0cd7cf39e67954f1210a07.
Same 246008 development / 19860 positives, 61503 locked holdout; no holdout evaluation or test predictions. CPU 4 threads, 1200 trees, no GPU control. Reviewer read whole JSON, reconciled 30 fold records (counts, deltas, mean/SD, additive metrics), 224 subgroup records (112 model/partition groups, counts, weighted losses), 18 block profiles / 197 distinct history columns, feature counts and missing-count bounds. Aggregate evidence only; row-level predictions and raw files unavailable. Exact pytest transcript absent for this run; successful completion of mandatory tests/lint reported by program. Pooled AUC/AP not reconstructible from aggregates.

| ID | Features | AUC | AP | Log loss | Brier | Delta vs E011 | Improved folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| E011 |233|.783069442|.274855267|.238514000|.066239865|0|--|
| E012 |223|.783651603|.275507143|.238340178|.066218347|+.000582161|4|
| E013 |201|.782530577|.273428641|.238729562|.066303172|-.000538865|3|
| E014 |269|.783633614|.276140042|.238314147|.066191503|+.000564172|3|
| E015 |289|.785220155|.278000875|.237786362|.066081168|+.002150713|5|
| E016 |325|.784889902|.276913803|.237934055|.066120571|+.001820460|5|
| E017 |233|.783807657|.276131236|.238245964|.066177309|+.000738215|3|

E015 beats all candidates on all four pooled metrics; fold deltas +.001801746/+.001017302/+.001988889/+.001522035/+.004394728; improves 31/32 overlapping subgroup AUCs (revolving loans -.000316119). E016 improves 32/32, but vs E015 AUC -.000330253, AP/loss/Brier also worse. Keep as reserve, not claim significance/equivalence. E013 vs E012 AUC -.001121026; card-covered subgroup E013 vs E011 -.003977017. E012 removes only direct BB; E015 includes BB windows so cannot infer BB useless. E017 diagnostic only. No causal decomposition or out-of-domain performance claim.

Relaxed vs conservative: BUR 400 extra rows, 297 apps with changed Float32 feature(s), 14 lose all eligible history; BB 278204 extra rows (2.3681% relaxed mapped rows), 70247 apps changed (28.5548% development), 151 lose all history. BB delinquency numeric status rate changes for 16563 applications; closure rate for 56671. Exact feature equality as reported; model is refit, effects need not be confined to changed input rows. Does not establish actual leakage or PIT correctness.

Elapsed 1066.925s, build 7.322s, summed candidate fold pipeline times 1029.344s, peak RSS 4.023 GiB. Decision: accept P3C for development research, freeze E015 input representation for P4. No rerun of CPU P3C; prior artifacts unchanged. GPU-first P4 with identical frozen splits, CatBoost/XGBoost CUDA, optional matched-feature LightGBM OpenCL. No final selection, holdout tuning, density weighting, monetary installment aggregation or production claims. Domain-score stress, paired uncertainty and calibration remain pending.

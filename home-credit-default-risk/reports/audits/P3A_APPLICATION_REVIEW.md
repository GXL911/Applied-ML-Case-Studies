# P3A review — application feature families

Date: 2026-11-25. Run 20261125T123107398106Z, commit 2e6bb7001cf3abd2a78f0115b032be65358105e3.
Uploaded p3a_application_summary.json SHA-256 9b83a3ec56f10e7ad113c62392b5218ae2e408174007cc29c440b55dfb739b55.
Local report confirms P2 artifact replay and unchanged frozen HCDR-VAL-v1.0, 246008 dev / 19860 positives; no holdout evaluation/test predictions. Independently checked 20 fold records, 100 subgroup records, all 13 feature profiles, fold means/SD, positive fold counts, deltas, and weighted loss/Brier identities across folds and all subgroup partitions. Row-level OOF files unavailable to reviewer.

| Experiment | Features | OOF AUC | AP | Log loss | Brier | AUC delta vs E003 | Positive folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| E003 |120|.756122497|.242810916|.246677854|.067904223|0|--|
| E004A |128|.764688257|.250373482|.244353406|.067480620|+.008565760|5|
| E004B |125|.756342922|.242600150|.246660061|.067917832|+.000220426|3|
| E004C |133|.764768659|.249984012|.244309721|.067481415|+.008646162|5|
| E004D |114|.755393234|.241638692|.246950503|.067973268|-.000729263|1|

A vs E003 fold AUC differences .008714/.007885/.008560/.009332/.008311. C vs A pooled AUC +.0000804023, AP -.000389470, loss -.000043686, Brier +.000000795; only two of five folds improve. E004C holds numerical AUC record, E004A chosen as parsimonious next-stage control, not an assertion of statistical equivalence. B inconclusive, D rejected as primary development model; retain for domain sensitivity (not proof of target-domain benefit).
A improves 19/20 subgroup AUCs; revolving loans -0.001183, cash loans +.009430. No bureau +.013477; card orphan +.017603; installment orphan +.010971. Subgroups overlap and no independent inference. A/B/C feature additions are deterministic transformations; no independent raw information. Column subsampling and search interact with feature representation.

All 13 profiles reconcile to 246008. Employment-age missing 44283; goods-credit missing 220; annuity-based ratios 10; family denominator ratios 1; 144 missing score summaries. Total elapsed 381.041s, peak RSS 3.600 GiB. OOF SHA-256 2473e32b8a010d4ed019676651dacfd74fb394a1383a9a39e21b2ff1611c4b83. Operator completed mandatory tests/lint before fit, exact transcript not included. No independent raw or OOF replay by reviewer.

Decision: accept P3A for development research. Use E004A as reference for E005–E011; preserve E004C as numerical best and possible later candidate. No test/holdout tuning, no production claims. P3B direct conservative history batch, no full-row dedup or installment monetary sums. Two-level aggregation, competition-vs-conservative comparison, domain stress, uncertainty and calibration remain distinct later experiments.

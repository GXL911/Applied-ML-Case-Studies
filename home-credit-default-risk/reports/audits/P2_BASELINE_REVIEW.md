# P2 final review — frozen validation and application baselines

Date: 2026-11-25. Run 20261125T121242341352Z, commit 9d4cc14d7e0cbfa2eee0b578de201ebf1dddae40.
Reviewed p2_baseline_summary.json SHA-256 ca36caf60e1d6573c5e7409a1ecb0ddbd2c3f3cf518a35ce2279abb4509bd3f9.
Data version 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654. Freeze HCDR-VAL-v1.0: 246008 development, 61503 locked holdout, 19860 development positives. Five folds: 49202,49202,49202,49201,49201; 3972 positives each. Operator reports no holdout evaluation or test predictions. Assignment/OOF files not uploaded; hashes recorded, not independently verified here.

| Model | Pooled OOF AUC | AP | Log loss | Brier | Mean fold AUC | Fold SD |
|---|---:|---:|---:|---:|---:|---:|
| E001 | .49999735 | .08072869 | .28054644 | .07421190 | .5 | 0 |
| E002 | .74809277 | .22777440 | .24919941 | .06850552 | .74809925 | .00241560 |
| E003 | .75612250 | .24281092 | .24667785 | .06790422 | .75613631 | .00311393 |

E003 vs E002 AUC +.00802973; AP +.01503651; log loss -.00252155; Brier -.00060129. Fold AUC differences +.00945468, +.00737083, +.00749370, +.00652681, +.00933930. All logistic fits converged (112–134 iterations); all folds improved on all four metrics. Pipeline comparison, not isolated architecture effect. Pooled dummy AUC slightly differs from .5 due to fold-specific priors. 15 fold records and 60 subgroup records independently reconciled: counts, class counts, fold AUC mean/SD, weighted log loss/Brier for every model and every partition. Pooled AUC/AP cannot be independently derived from fold or subgroup aggregates.

Selected E003 subgroups: no bureau 35200 rows, 10.162% positive, AUC .732667 vs bureau .758518; installment orphan present 23866, 5.833%, AUC .725072 vs no orphan .757328; card orphan present 7322, AUC .734375 vs logistic .734656; revolving loans 23374, AUC .753958 vs logistic .753766, log loss/Brier slightly worse than logistic. EXT_SOURCE_1 missing vs observed AUC .755199/.756147, rates 8.530%/7.482%. These are overlapping descriptive groups, not independent tests, causal claims or fairness certification.

Runtime 193.787s; cumulative fold times dummy .038s, logistic 85.459s, LGBM 97.312s. Process peak RSS 5.469 GiB. Operator reached success after code's mandatory test/lint subprocesses; exact test transcript not supplied. No independent raw/OOF replay or CI verification.

Decision: P2 accepted within development protocol; E003 baseline champion, E002 linear comparator. Freeze exact IDs and OOF hashes for comparisons. P1 constraints remain. Domain-score stress test and calibration/paired uncertainty deferred; no claim of test performance. P3A uses predeclared fixed feature-family ablation under E003 settings, verifies baseline and assignment artifacts locally, no holdout/test model evaluation.

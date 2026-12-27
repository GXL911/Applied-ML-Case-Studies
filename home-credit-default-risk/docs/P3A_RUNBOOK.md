# P3A — Application feature-family experiment batch

Status: implemented, local execution pending. Control E003 (development OOF AUC .7561224969180855), unchanged frozen HCDR-VAL-v1.0. Use python -m hcdr.run_p3a after git pull --ff-only. Preserve P2 summary and artifacts; do not rerun P2/P1 just to start P3. The runner verifies exact reviewed P2 report hash, raw manifest, frozen assignment hashes and local baseline OOF hash/alignment; recomputes baseline metrics from predictions and development labels; requires identical baseline config and listed package versions. No holdout evaluation or test predictions.

## Preregistered experiments

E004 is subdivided into four distinct experiment IDs (not reuse of existing runs). Each uses identical 1200-tree LightGBM parameters and frozen folds; no search or early stopping. E003 uses stored reference OOF rather than refitting. 20 new fits. No selection using holdout or competition test outcomes.

| Experiment | Inputs | Hypothesis |
|---|---|---|
| E004A | 120 + 8 ratios | Explicit domain ratios improve representation under fixed tree budget |
| E004B | 120 + 5 external-score summaries | Score agreement and availability add information beyond individual fields |
| E004C | 120 + 13 A/B features | Families provide complementary signals |
| E004D | 114 raw fields (remove all 6 bureau-query fields) | Sensitivity to a family with documented domain shift; dev AUC cost is measurable, target-domain benefit not established |

Primary: pooled OOF ROC-AUC; secondary AP/log loss/Brier, fold deltas, ten existing subgroup partitions. Provisional screening (not significance or final acceptance): positive pooled AUC and majority of folds improving, review magnitude and secondary metrics; conflicting results remain inconclusive. E004D is a sensitivity check, not a rule to drop shifted features. Different feature sets interact with column subsampling and tree search: this is a pipeline-level intervention. Reuse same development folds for subsequent feature engineering; recognize adaptive selection optimism. Paired OOF uncertainty and calibration remain later tasks.

## Feature registry v1 — 13 proposed, implemented derived columns

All use application_train application-level input, no joins, no fitted parameters, no labels, no history. Output Float32 or compatible numeric. Prediction availability inherited from source, not independently verified production PIT. E004A/E004C for ratios; E004B/E004C for summaries. Invalid or nonfinite inputs produce missing; denominators strictly positive; numerator nonnegative; overflow becomes missing. Employment sentinel already mapped to missing by baseline. Source units unverified: ratios are numerical proxies, not actual underwriting measures.

| Name | Definition |
|---|---|
| APP_CREDIT_INCOME | AMT_CREDIT / AMT_INCOME_TOTAL |
| APP_ANNUITY_INCOME | AMT_ANNUITY / AMT_INCOME_TOTAL |
| APP_ANNUITY_CREDIT | AMT_ANNUITY / AMT_CREDIT |
| APP_GOODS_CREDIT | AMT_GOODS_PRICE / AMT_CREDIT |
| APP_CREDIT_ANNUITY | AMT_CREDIT / AMT_ANNUITY; not exact loan term |
| APP_INCOME_FAMILY | AMT_INCOME_TOTAL / CNT_FAM_MEMBERS |
| APP_CHILDREN_FAMILY | CNT_CHILDREN / CNT_FAM_MEMBERS |
| APP_EMPLOYED_AGE | -DAYS_EMPLOYED / -DAYS_BIRTH; employment <=0 and birth <0 after sentinel handling |
| APP_EXT_COUNT | Number of finite EXT_SOURCE_1/2/3 |
| APP_EXT_MEAN | Mean of finite scores (nonnegative observed scores; missing if none) |
| APP_EXT_MIN | Minimum finite score; missing if none |
| APP_EXT_MAX | Maximum finite score; missing if none |
| APP_EXT_RANGE | Max minus min; 0 for single observed score, missing if none |

These do not create new independent raw information; may help limited-capacity learners represent interactions. Do not infer source agreement from range without considering count and source comparability. No approved deployment claim. Feature status IMPLEMENTED pending OOF validation; tests cover invalid denominators, sentinel behavior, empty/partial scores and query scope. Raw columns unchanged. No P1 restrictions relaxed.

## Outputs and gate

Local artifacts/experiments/P3A-<run_id>/oof.parquet and run.json. Aggregate reports/audits/p3a_application_summary.json includes 20 fold records, four candidate summaries, deltas against replayed E003, feature counts and missingness, 10 subgroup partitions for reference and candidates, artifact hashes and runtime. Upload aggregate JSON only. Baseline replay is not a new model fit. No holdout or test outcome metrics. The domain-score stress test remains deferred (availability slices are not a substitute). Next sprint: one-at-a-time relational families under fixed folds, with conservative and competition eligibility documented.

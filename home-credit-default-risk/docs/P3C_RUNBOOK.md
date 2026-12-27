# P3C — source ablation, hierarchical and recent history

Run git pull --ff-only, then python -m hcdr.run_p3c --device gpu from home-credit-default-risk. GPU is now default; see GPU_EXECUTION_POLICY.md. Explicit --device cpu preserves original CPU design.
Preserve P2/P3A/P3B JSON and OOF artifacts. The runner checks reviewed hashes, original raw manifest and split hashes, environment/config, E011 OOF alignment/metric replay, and rebuilt direct block feature names, row counts, coverage and missing counts. Matching profiles do not prove identical feature values. Existing default conservative P3B predicates are unchanged; optional relaxed Bureau mode is new.

## Fixed experiment batch

Same 1200-tree LightGBM and five frozen development folds; no search or early stopping. Replay historical E011 CPU OOF. CPU mode runs 30 new fits; GPU mode runs 35 including five matched-device E011 control fits. Compare candidate deltas to matched-device control; historical CPU deltas separately recorded. GPU parameters and backend documented in GPU_EXECUTION_POLICY.md.

| ID | Input | Hypothesis |
|---|---|---|
| E012 | E011 minus BB | BB's conditional incremental value |
| E013 | E011 minus BB and CARD | compact four-source candidate; comparison to E012 isolates conditional CARD addition under these sets |
| E014 | E011 + 36 hierarchy features | equal-loan representation adds value |
| E015 | E011 + 56 recent features | recent windows add value |
| E016 | E011 + both extensions | complementary representation |
| E017 | E011 with BUR/BB relaxed-only | sensitivity to those exact time exclusion rules, diagnostic only |

E017 retains the same 233 feature names/ordering, changes only eligible BUR/BB inputs: all raw Bureau snapshots and mapped balance months (including zero/positive if present); no unmapped balance rows. It may include nonavailable information; no promotion based on its score. Not a full Competition Track comparison for other sources. Compare covered application counts, eligible raw rows, exact Float32 feature-change counts (NaNs treated as equal) and model metrics. No actual timestamp availability guarantee.

## Extensions

Four sources BB, POS, CARD, INST, same conservative eligibility as P3B. Signals: numeric BB status 0–5 only, POS/CARD SK_DPD, signed installment payment lag; null/nonfinite signals excluded from numeric summaries. BB numeric status is ordinal, not days. Hierarchy groups by application and loan ID, takes per-loan mean and positive-record rate, then mean/max/count over loans for each. The hierarchy ROWS count is loans, not raw observations; explicit counts/availability and missing rules use shared finish helper. Nine per source, 36 total. Direct features remain present: augmentation tests incremental value, not a matched-size replacement comparison.

Window features: months -3..-1 and -12..-1 for BB/POS/CARD; actual payment day -90..-1 and -365..-1 for INST with both dates historical. Windows overlap by design. Each window gives row count, loan count, mean/max/nonmissing count of signal, positive rate and availability; seven per window, 56 total. No inferred calendar time, no amounts or dedup in INST. No fitted parameters, no outcome inputs in feature aggregation.

Primary OOF AUC, secondary AP/log loss/Brier, five fold deltas, original 32 subgroup slices. Compact candidates need magnitude/stability review, not automatic promotion. E014–16 compare extensions under fixed model settings; not isolated causal effects. E017 excluded from promotion. Feature profiles, changed-feature counts, resources and OOF hash included. Four temporal tests plus four compute-policy tests added (55 total expected), local run pending. No holdout/test evaluation. Upload only reports/audits/p3c_temporal_summary.json. Domain-score stress, paired uncertainty, calibrated evaluation and further conditional ablation remain subsequent work.

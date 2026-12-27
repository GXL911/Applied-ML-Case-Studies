# Active bureau and payment history

Freeze HCDR-VAL-v1.0, the original five development folds and the E015
31-leaf, 1,200-tree LightGBM configuration. Reuse the verified applicant-local
features and four existing prediction columns. This study asks whether the
payment block adds useful information after introducing active-bureau ratios.

| Active bureau | Original E015 payment inputs | Add latest-five summary | Add latest-five summary and order contrast |
| --- | --- | --- | --- |
| Baseline | E015 | K_INST_5 | K_INST_5_ORDER |
| Add the two E021 ratios | E021 | HCDR-E026 | HCDR-E027 |

For the two new arms use E015 fields, then the E021 ratio columns, then the
previously audited payment columns in their original order. E027 differs from
E026 by the two order contrasts on the same selected payment rows. Keep the
point-in-time filters, raw-payment row grain, missingness, fold-local category
encoding and all model settings fixed.

## Comparisons

Pooled development ROC-AUC is primary. Test E026−E021 for latest-five
summaries, E027−E026 for order at fixed row selection, and E027−E021 for the
whole payment block on E021. Report paired DeLong 95% intervals conditional on
the saved predictions, Holm-adjusted p-values across these three comparisons,
and all five fold differences. Report average precision, log loss and Brier as
secondary metrics. A positive pooled gain with a positive paired interval,
Holm p below 0.05, and at least four positive folds supports promoting a
combination on this development split. Keep smaller or inconsistent results
as evidence for further diagnostics.

Compare the two increments with their corresponding increments without the
active ratios. These differences of AUC differences describe interaction on
this split. Also report the planned contrasts among usable active loans, among
applications with both order features observed, their intersection, and where
order is missing. Subgroup comparisons are descriptive. Adding columns also
changes the fitted learner and its feature subsampling, so a contrast estimates
the effect of the feature package in this pipeline.

## Execution

Run `python -m hcdr.run_active_payment --workers 5` in the CPU research
environment from the project directory. Expect ten new four-thread fits.
Checkpoint each model's validation predictions. `--resume` accepts the printed
run directory. Verify frozen IDs, row alignment, artifact hashes, and combined
OOF results. This stage covers five-fold development only.

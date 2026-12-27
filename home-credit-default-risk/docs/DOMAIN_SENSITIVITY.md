# Coverage and product sensitivity for the scored pipeline

The frozen five-fold development AUC remains the primary readout. This audit
adds two stress scenarios for fixed OOF scores. Use only the development risk
labels and the official test feature distribution. The scenarios are defined
before evaluating their results.

1. Match the test proportion with eligible bureau-month (`BB_AVAILABLE`) history.
2. Match the joint test proportions for that history flag, missing `EXT_SOURCE_1`,
   and current cash or revolving contract type. These are the concrete coverage
   and product differences previously documented in P1 and the BB ablation.

Within a cell, keep the development records, labels and predictions. Multiply
their weights by the test cell share divided by the development cell share.
The resulting AUC uses weights on both members of every positive-negative pair.
Report cell counts, AUC, error share, Kish effective sample size, and rank
changes across scenarios. A large error share paired with a large opportunity
share reflects the size of the stratum. An elevated error rate requires a lower
conditional pair AUC. Record fold deltas with the same pooled weights for each
scenario.

Compare E015, the three payment variants, E021, E030, and the two historical BB
ablation arms. Also check one fixed 50/50 probability blend of E030 and
latest-five-plus-order to test whether the two feature routes provide useful
complementarity. The blend weight is fixed. Report the exact pair decomposition
and the plain paired development interval for the blend against E030. Stress
estimates are descriptive, with recorded weights and fold variation.

These scenarios model a change in the distributions of the stated cells and
carry over the development outcomes and score behavior within each cell. The
actual relationship within the test cells is unobserved. Use the results to
diagnose sensitivity and compare a fixed candidate, with Kaggle performance
determined by official scoring. Holdout labels remain outside the audit.

Run `python -m hcdr.run_domain_sensitivity` from the project directory in the
research environment. The aggregate JSON records inputs and cohort counts.

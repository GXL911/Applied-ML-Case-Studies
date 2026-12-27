# Recent active POS obligations

The experiment keeps the five frozen development folds and E030 model
configuration. The same latest historical active POS snapshots determine
coverage in all three new arms. A constructed pair had identical values in
the 19 existing POS columns and both recent POS windows. Each had one active
loan with a snapshot two months old. Its remaining installment count was two
for one applicant and five for the other. The new amount fields distinguish
these applicants while the coverage and timing fields agree.
[Protocol](../../docs/POS_OBLIGATIONS_EXPERIMENT.md)

| Arm | Ordinary OOF | Delta vs E030 | Positive folds | BB stress delta | Joint stress delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| E030 | 0.787480 | — | — | — | — |
| E038 active count and age | 0.786601 | −0.000879 | 0/5 | −0.001333 | −0.001216 |
| E039 also remaining count sum and max | 0.788632 | +0.001152 | 5/5 | +0.001807 | +0.001968 |
| E040 also active-loan positive DPD flag | 0.788364 | +0.000884 | 5/5 | +0.000933 | +0.001127 |

E039−E030 has a conditional paired 95% interval of [+0.000366, +0.001938],
Holm p=0.01622. E039 improved in all folds in both composition stresses.
At fixed snapshot rules, E039−E038 is +0.002031, with interval
[+0.001250, +0.002812]. The E039 intervention includes both remaining
installment columns and the preceding timing and count fields. This comparison
supports the fixed bundle. A removal test would estimate what the remaining
columns do by themselves on E030.

There are 93,061 development applicants with qualifying snapshots and 18,955
of 48,744 test applicants. Within the covered development set E039−E030 is
+0.001685, interval [+0.000266, +0.003103]. Positive DPD occurred in 826
development cases (178 positives) and 205 test cases. In this small subgroup
E040−E039 is +0.012658 in the descriptive analysis. Its corresponding all-row
change is −0.000268 (interval [−0.000999, +0.000463]). The DPD supplement
therefore stays exploratory. The matched-composition AUCs reuse the development
labels within cells. Test coverage is an input measurement.

Fifteen new OOF fits were completed. Applicant IDs, checkpoints and pooled
AUCs were independently rechecked. All 119 tests passed.

In the prior high-error stratum comparison, the positive applicant is a cash
loan applicant with bureau-month history and observed `EXT_SOURCE_1`; the
negative shares the first two properties and is missing `EXT_SOURCE_1`.
E039 moved the conditional ranking rate from 0.76171 to 0.76411. The reverse
pairing and both within-group comparisons also improved. This is a descriptive
decomposition of the same OOF predictions.

## External comparison

E039 is the candidate for testing improvement in a single model. E030's
Private AUC of 0.78941 is the matched online benchmark. The previously prepared
three-model blend tests a separate question and should be compared with the
current best two-model Private AUC of 0.79095. Its development gain is
+0.000861. Scoring each candidate in isolation preserves these comparisons.
E039 was fitted on 307,511 labelled applications. It preserves the first 294
E030 columns exactly and adds four POS columns. The 48,744 official test IDs
and exact predictions from the saved model were verified. Both candidates
were scored on Kaggle. E039 submission `59067417` reached 0.79670 Public and
0.79164 Private, changes of −0.00236 and +0.00223 from E030. The three-model
blend submission `59067424` reached 0.79724 Public and 0.79085 Private,
changes of −0.00047 and −0.00010 from the earlier two-model blend. E039 has
the highest recorded Private AUC in the project.
[Scoring receipts](p6_e039_three_model_kaggle_scores_20261128T193914186921Z.json)

[E039 full-fit receipt](../../artifacts/experiments/P6-E039-20261128T193914186921Z/run.json) ·
[E039 candidate CSV](../../artifacts/experiments/P6-E039-20261128T193914186921Z/E039_pos_remaining.csv) ·
[Three-model candidate CSV](../../artifacts/experiments/P6-three-model-20261128T191916145780Z/E030_K5_ORDER_E018_fixed_blend.csv)

[Local POS diagnostics](pos_obligations_20261128T193511692950Z.json) ·
[Three-model development comparison](third_model_blend_20261128T191357316618Z.json) ·
[Two-model blend Kaggle receipt](p6_e030_k5_blend_kaggle_score_20261128T185439446210Z.json)

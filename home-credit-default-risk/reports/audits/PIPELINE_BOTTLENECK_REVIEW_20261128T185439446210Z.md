# Pipeline and bottleneck review after E030

E030 is the current single-model reference for online comparison. The exact
score receipt is 0.79906 Public and 0.78941 Private. Development uses the
frozen 246,008 application population. The one-time P5 holdout remains a
record of its earlier E015 versus heterogeneous blend comparison.

| Stage | What is carrying the result | Remaining constraint |
| --- | --- | --- |
| P0 data and replay | Ten raw file hashes and exact saved CSV replay bind recent submissions to the source data. | Historical reproduction from a clean checkout needs the saved artifacts and matching code. P5 retains a runner-source fingerprint gap. |
| P1 grain and availability | Owner and time filters make relational features applicant-local. | Absolute data availability and installment-event semantics remain uncertain. 640,905 installment candidate keys have multiple rows. |
| P2 current application | Dummy 0.499997, logistic 0.748093, application LightGBM 0.756122. | A static input cannot express behavior visible only in past loans. |
| P3A current ratios | Eight ratios raised AUC to 0.764688 (+0.008566). | Generic external-score aggregates provided a much smaller additional point estimate under this configuration. |
| P3B and P3C relational representation | Six source aggregates raised AUC to 0.783069 (+0.018381). The eight windows raised it to 0.785220 (+0.002151). | Means and separate status rates discard same-loan relationships. For E021, two status-linked debt ratios added +0.001856 in development and +0.00284 on Kaggle Private over E015. |
| P4 model and score combination | On E015 features, the tested stand-alone family alternatives did not show a clear win. The tested 63-leaf change at 1,200 trees reduced AUC in every fold with either E015 or E021 inputs. | Model diversity can help through score combination. The earlier E015/CatBoost blend had an uncertain paired gain on the locked holdout. |
| P5 validation | Frozen folds enable paired, same-application comparisons. Earlier E015 locked AUC was 0.787852. | Development reflects its original population mix. P1 domain OOF AUC was 0.86253. The weighted diagnostic below adds measured coverage stress. |
| P6 online | E030 added recency, previous product and usable-amount status. Private improved +0.00036 over E021 and +0.00320 over E015. | The increment is small. Public and Private score changes differ, and the platform provides aggregate scores. |
| P7 reporting | Reviewed reports, immutable fold artifacts and online receipts now show the full empirical chain through E030. | The repository-wide clean replay and stage postmortem remain separate work. |

## Validation change and error location

The frozen AUC and two explicit weighted readouts now accompany the saved
predictions. The bureau-month flag covers 73,633 of 246,008 development rows
and 42,251 of 48,744 test rows (29.93% and 86.68%). The joint scenario matches
that flag, missing `EXT_SOURCE_1` and current contract type. Kish effective
sample size falls from 246,008 to 97,025 in the BB-only scenario and 92,685 in
the joint scenario. Each of the two revolving/BB-covered joint cells has only
four development positives. The weighted AUC is conditional on development
within-cell outcomes and score behavior, with test cell proportions supplied.

Under the joint scenario, the cash-loan cell with bureau-month history and
observed `EXT_SOURCE_1` accounts for 25.43% of E030 weighted errors when both
members of the pair are in that cell (24.81% of pair opportunities, pair AUC
0.77647). Pairs with a positive in that cell and a negative in the corresponding
missing-`EXT_SOURCE_1` cash cell account for 18.81% of errors (17.22% of pair
opportunities, pair AUC 0.76171). The opposite pairing has AUC 0.80021.
These groups identify where a targeted feature needs to improve ordering.

## Fixed score combination

| Score | Frozen OOF | BB-only stress | BB, EXT_SOURCE_1 and contract stress |
| --- | ---: | ---: | ---: |
| E021 | 0.787076 | 0.782009 | 0.781095 |
| E030 | 0.787480 | 0.782863 | 0.781849 |
| E030 and K_INST_5_ORDER, equal weights | 0.788466 | 0.783940 | 0.783031 |
| Equal-blend increment vs E030 | +0.000986 | +0.001077 | +0.001182 |

The planned blend gained in five of five ordinary folds and four of five in
each stress scenario. Its paired ordinary OOF 95% interval is [+0.000525,
+0.001447], conditional on this set of predictions. The previous direct
feature merge on E021 was much smaller (+0.000161) and uncertain. These two
studies have different controls and provide different evidence on the two ways
of combining predictions and inputs.

Exploratory averaging controls with E030 also gained. E015 contributed
+0.000676 ordinary and +0.000465 joint-stress AUC. E021 contributed +0.001038
and +0.000990. The payment blend versus the E021 blend differed by −0.000052
on ordinary OOF (paired interval [−0.000514, +0.000409]). General averaging
effects remain plausible, and the payment model has the larger joint-stress
point estimate. Keep E030 as the strongest online reference and retain the
fixed blend as a development challenger.

Both parent CSVs replayed exactly from their saved models. The equal-weight
CSV was generated locally and checked against the official order for all
48,744 IDs. Its SHA-256 is
`9b146298a079a4b460b4e7149aec908e94fa53dfe36ed4764445ec390c1be93b`.
All 113 project tests passed. Kaggle submission `59066127` scored 0.79771
Public and 0.79095 Private, changes of −0.00135 and +0.00154 respectively
from E030. The equal blend now leads the recorded Private scores. The
development and stress estimates above were computed before this submission.

[Validation protocol](../../docs/DOMAIN_SENSITIVITY.md) ·
[Aggregate results](domain_sensitivity_20261128T185439446210Z.json) ·
[Blend score](p6_e030_k5_blend_kaggle_score_20261128T185439446210Z.json) ·
[E030 score](p6_e030_kaggle_score_20261128T184828635851Z.json)

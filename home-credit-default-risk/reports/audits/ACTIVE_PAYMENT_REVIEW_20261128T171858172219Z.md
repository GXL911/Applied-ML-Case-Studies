# Active bureau and payment history results

This development study used 246,008 applications and 19,860 positives across
the five frozen HCDR-VAL-v1.0 folds. Four arms reused verified predictions.
The two new arms completed ten fits in 125 seconds. Each saved checkpoint and
pooled AUC was independently validated. The evidence level is E2.

| Active-bureau inputs | Original payment inputs | Latest-five summary added | Latest-five summary and order added |
| --- | ---: | ---: | ---: |
| Original | 0.785220 | 0.785365 | 0.785514 |
| Two E021 ratios added | 0.787076 | 0.787138 | 0.787237 |

| Increment with E021 ratios | Δ AUC | Paired 95% interval | Positive folds |
| --- | ---: | --- | ---: |
| Latest-five summary over E021 | +0.000062 | [−0.000705, +0.000829] | 2/5 |
| Order over the same latest-five summary | +0.000099 | [−0.000641, +0.000839] | 3/5 |
| Summary and order over E021 | +0.000161 | [−0.000605, +0.000927] | 4/5 |

All three Holm-adjusted p-values were 1.0. Relative to their increments without
active-bureau ratios, the latest-five and order increments changed by −0.000083
and −0.000051 respectively. The observed effects do not meet the pre-registered
promotion criterion. Retain E021 as the reference and keep both configurations
as inconclusive development results. The intervals are conditional on the OOF
predictions. They do not include training or split variation.

Among the 130,998 applications with both usable active loans and observed
payment order (10,552 positives), the complete payment block added +0.000845
(paired interval [−0.000226, +0.001917]). This group accounts for 53.25% of
development and 55.67% of the frozen, unlabelled Kaggle test inputs. The group
result is descriptive and its uncertainty remains substantial. This run used
development labels only. The submitted E021 private AUC remains 0.78905.

## Label-free audit of the next previous-application hypothesis

The current `previous_block` aggregates requested amounts, final credit amounts,
dates and status separately. A two-application fixture with the same two
approved loans for each application swapped the final credit amounts across
the loan dates. The actual code returned identical values in all 22 previous
application features. The latest approved loan's final credit divided by its
requested amount was 95.83% for one application and 83.33% for the other.

In the frozen development population, 231,988 applications had a strictly
historical approved loan. The latest prior decision day was tied for 17,064.
Among applications with a unique latest prior approval, 209,298 had both amounts
finite and positive. The following figures use these applications and no labels.

| Latest approved product | Applications | Final amount below request | Equal | Above request |
| --- | ---: | ---: | ---: | ---: |
| Consumer loans | 124,476 | 39.87% | 22.73% | 37.40% |
| Cash loans | 71,319 | 0.00% | 14.82% | 85.18% |
| Revolving loans | 13,503 | 0.91% | 98.91% | 0.18% |

Product mix is a competing explanation for predictive value. A subsequent
paired comparison can put the latest approved product on E021 first, then
add the same-row amount ratio on the same eligible population. A tie in the
latest decision day has no defined loan order. This audit establishes coverage
and a representational gap. The ranking effects of these fields are unmeasured.

[Pre-registered protocol](../../docs/ACTIVE_PAYMENT_EXPERIMENT.md) ·
[Aggregate results](active_payment_20261128T171858172219Z.json) ·
[Previous application feature code](../../src/hcdr/relational_features.py)

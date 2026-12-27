# Latest approved application results

Twenty-five new fits completed in 282 seconds on the five frozen development
folds (246,008 applications, 19,860 positives). The E021 scores replayed
exactly. Saved fold checksums and pooled AUCs were independently verified.
The conclusions cover development evidence (E2).

| Arm | Added field | OOF AUC | Δ from preceding arm | Paired 95% interval | Positive folds |
| --- | --- | ---: | ---: | ---: | ---: |
| E021 | Control | 0.787076 | — | — | — |
| E028 | Recency | 0.787009 | −0.000067 | [−0.000799, +0.000665] | 3/5 |
| E029 | Product | 0.787341 | +0.000333 | [−0.000389, +0.001055] | 4/5 |
| E030 | Amount availability | 0.787480 | +0.000138 | [−0.000593, +0.000869] | 4/5 |
| E031 | Amount direction | 0.787102 | −0.000378 | [−0.001115, +0.000359] | 1/5 |
| E032 | Amount magnitude | 0.787265 | +0.000163 | [−0.000582, +0.000908] | 3/5 |

The pre-registered combined amount contrast E032−E030 was −0.000215
(interval [−0.000957, +0.000527], three positive folds). All six Holm-adjusted
p-values were 1.0. E030 had the highest observed pooled AUC. In a secondary
direct contrast it gained +0.000404 over E021 (interval [−0.000335, +0.001142],
three positive folds). Retain E021. Treat product as a weak lead and the two
amount encodings as inconclusive for improvement under this protocol.

## What distinguished the explanations

- Product. A descriptive decomposition of E029−E028 assigned +0.000232 of
  pooled AUC to positive-negative pairs across the product groups and +0.000101
  to within-group pairs. The grouping includes applications without a unique
  approval as their own group. This is a decomposition of the observed change.
- Availability. All 5,626 chosen rows with unusable amounts were revolving
  loans. The availability step gained +0.000138 overall. Across all 19,129
  revolving cases with a unique approval, it changed AUC by −0.000901, with a
  descriptive interval [−0.003295, +0.001492]. This gives weak evidence for the
  availability explanation. Because the models refit across all applicants,
  each arm can change rankings even within a group with constant availability.
- Direction and magnitude. Within 209,298 usable amount pairs, adding both
  fields changed AUC by −0.000263 (interval [−0.001053, +0.000526]). The combined
  increments for consumer, cash and revolving loans were +0.000151, −0.000893
  and −0.000897 respectively, each with an interval spanning zero. For cash
  loans, adding direction alone reduced AUC in all five folds (−0.001633), a
  descriptive subgroup result. Cash loan directions consist of equality and
  increases in the observed usable amounts. Consumer loans have substantial
  support in all three directions, yet their combined increment is small.

The latest unique approval was present for 214,924 development applications
and 43,467 of 48,744 unlabelled test applications. A usable amount pair was
present for 209,298 and 42,784 respectively. Among unique revolving approvals,
the usable share was 70.59% in development and 82.45% in test. These are input
coverage measurements. The fitted models were evaluated on development only.

Intervals are conditional on one set of OOF predictions. A nested contrast
estimates the incremental performance of that feature package at its position
in the ladder. The observed effects allow timing, product, amount and fitting
effects to coexist and provide no identification of lenders' causal decisions.

[Pre-registered protocol](../../docs/PREVIOUS_APPROVAL_EXPERIMENT.md) ·
[Aggregate report](previous_approval_20261128T174700778925Z.json)

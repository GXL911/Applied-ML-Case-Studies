# P1.4A — Temporal availability review

Date: 2026-11-25. Data version 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (operator-reported; raw files not rehashed).
Evidence: uploaded time profile (25 x 11), chronology (7 x 9), dictionary extract (20 x 4); local pytest 18/18 and Ruff pass. Reviewer read every CSV row, checked unique keys, sign and chronology partitions, 18 distinct field names covered by dictionary, and matched all 25 time profiles against P1.3A row/null/sign/sentinel counts. Dictionary decoded CP1252 locally; extracted verbatim text not committed.

## Findings

- Application ordinary dates all <=0. Employment sentinel excluded from diagnostic arithmetic; 37,672 train and 5,801 test phone-change zeros have unresolved meaning. No proof of within-day availability.
- Bureau planned remaining duration DAYS_CREDIT_ENDDATE: 602,603 positive (35.108%), 883 zero, 105,553 null. Positive planned dates alone are not leakage. Extremes -42,060 to +31,199 days; factual end date minimum -42,023, update minimum -41,947 despite credit start minimum -2,922. Flag chronology/range anomalies, do not automatically recode.
- Bureau DAYS_CREDIT_UPDATE: 17 positive (max +372), 605 zero. Dictionary refers to receipt of latest bureau information. Positive timestamps are a direct as-of warning; isolate entire snapshots (not only date column) in conservative track. Same-day snapshots lack within-day ordering; exclude by default in conservative track. Investigate affected entity/application counts and overlap with monthly records. Neither negative timestamp nor filtering proves production availability.
- Previous DAYS_DECISION all negative; 224,392 ordinary positive DAYS_LAST_DUE_1ST_VERSION (max +2389), 705 zero. Dictionary wording conflicts with field name regarding first/last due; treat original schedule interpretation as provisional; exclude from conservative feature set pending semantic review. DAYS_TERMINATION describes expected termination, not confirmed realized closure. Other ordinary previous dates all negative.
- Bureau balance MONTHS_BALANCE: 610,965 at 0 (2.238%), no positive; -96 to 0. Dictionary calls -1 freshest, 0 not separately explained for this table. POS and card all -96 to -1. POS dictionary describes 0 in general but no such rows observed. Exclude bureau month 0 from conservative track; no independent ingestion timestamps. 3,120,184 unmapped bureau rows from prior FK audit; overlap with month 0 and update exceptions not yet measured.
- Installments planned dates all negative (-2922 to -1); actual dates -4921 to -1, 2,905 null. 13,602,496 comparable records: early 9,309,477 (68.4395%), on date 3,146,350 (23.1307%), late 1,146,669 (8.4298%). These are payment-record-weighted, NOT completed-installment or borrower rates. Early partial payment does not establish obligation settlement; actual payment additivity and exact duplicates still unverified. Dates earlier than -2922 warrant cross-source investigation, not automatic deletion.

## Chronology (left before right / equal / after / comparable)

| Comparison | Before | Equal | After | Comparable |
|---|---:|---:|---:|---:|
| bureau actual end vs credit application |20|2020|1080735|1082775|
| bureau update vs credit application |135|9374|1706919|1716428|
| previous first drawing vs decision |7|8688|54010|62705|
| previous first due vs decision |0|21|956483|956504|
| previous last due vs first due |0|19245|766683|785928|
| previous expected termination vs decision |0|0|771236|771236|
| actual payment vs scheduled installment |9309477|3146350|1146669|13602496|

The first three comparisons have numeric reversals (20,135,7 respectively); may reflect source date definitions, corrections, or defects. Not proven invalid rows. Denominators exclude null/nonfinite/sentinel dates. Compare only within table and common reference; not a proof of source ingestion ordering.

## Provisional feature eligibility policy

Two tracks: competition reproduction (preserve raw with documented semantics, no claim of real-world eligibility) and conservative relative-time proxy (not verified strict production PIT). For bureau snapshots, exclude update >=0 and credit application >=0 under conservative policy; flag extreme chronology and unresolved fields. For bureau balance exclude month >=0, isolate unmapped keys, and do not use ambiguous parent snapshots to enrich child features; conservative combined features should filter unsafe parent IDs. POS/card month <0 is necessary but not sufficient. Previous decision <0 is necessary; block ambiguous lifecycle fields until register review. Installment actual event time <0 necessary for realized payment features; missing actual date cannot support realized payment, no monetary sums until semantics validated. Application snapshot field availability and external score generation time not independently verified. No global feature-level PIT approval.

## Next
P1.4B quantify exception impact and overlap (distinct IDs, affected current applications, conditional counts), not infer exact arrival times. Keep raw immutable. Build a feature-level eligibility register during P3; P1.5 drift and validation review remain pending. No target analysis or model training.

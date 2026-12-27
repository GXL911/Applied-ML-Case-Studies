# Research Protocol

Version: 1.0  
Status: Proposed repository-wide standard

## 1. Research workflow

### Step 1 — Source reconstruction
Read the official competition description, data page, evaluation definition, rules, and field dictionary. Record ambiguities rather than silently resolving them.

### Step 2 — Problem formulation
Define the prediction unit, target, prediction time, intended use, metric, and what constitutes a valid feature.

### Step 3 — Data reconstruction
Determine table grain, keys, relationships, time semantics, missingness, duplicates, and train/test construction.

### Step 4 — Validation pre-registration
Write the split strategy, leakage controls, primary metric, secondary metrics, uncertainty procedure, and holdout access policy before model iteration.

### Step 5 — Baseline
Build simple baselines first. Confirm the full pipeline and metric implementation before increasing complexity.

### Step 6 — Controlled experiments
Change one primary factor at a time. Preserve the same split assignments and record all results, including failures.

### Step 7 — Critical evaluation
Perform ablation, error analysis, calibration, robustness, subgroup analysis, and sensitivity checks appropriate to the task.

### Step 8 — Reproduction and reporting
Re-run the selected pipeline from a clean environment, verify artifacts, and write a report that separates observations, interpretations, and recommendations.

## 2. Claim–evidence discipline

Every material conclusion in a report should be classifiable as one of:

- **Observation:** directly measured or inspected.
- **Interpretation:** an explanation consistent with observations.
- **Hypothesis:** a proposed mechanism requiring further testing.
- **Decision:** an action chosen under stated constraints.

For each claim, record its evidence level and limitations.

## 3. Falsification

Before running an experiment, specify at least one result that would weaken or reject the hypothesis. Avoid post-hoc explanations that make every outcome appear supportive.

## 4. Validation integrity

- Keep the holdout sealed from feature selection and hyperparameter tuning.
- Fit learned preprocessing only on the relevant training partition.
- Generate target-dependent encodings out-of-fold.
- Do not use validation labels to construct features.
- Do not choose experiments by repeated public leaderboard probing.
- If a validation protocol changes, increment its version and explain why. Results from different validation versions are not directly interchangeable.

## 5. Statistical reporting

Report sample counts and positive counts alongside metrics. Where practical, report confidence intervals and paired comparisons. Distinguish practical effect size from statistical uncertainty.

## 6. Reproducibility

A reported result must be traceable to:
- source/data fingerprint;
- immutable split manifest;
- source-code commit;
- configuration;
- random seed;
- environment lock;
- metric implementation;
- output artifact checksum.

## 7. Final report standard

The final report must state:
- what was tested;
- what was not tested;
- what evidence supports each conclusion;
- which experiments failed or were inconclusive;
- whether results are competition-specific or valid at a real decision-time cutoff;
- what additional evidence is required before deployment.

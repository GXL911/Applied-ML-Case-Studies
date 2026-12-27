# P5 recorded local execution

This record describes the completed local bootstrap-based protocol. The
[repository P5 procedure](P5_RUNBOOK.md) specifies a separate DeLong-based
decision rule. The saved local report establishes the one evaluation performed
on this split. Both procedures honor the recorded access marker and the shared
checkout lock.

P4 selected E015 LightGBM CPU as the reference. This protocol preregisters one
challenger with equal probability weights on E015 and E018 CatBoost GPU. The
P4 evidence and candidate specification are identified in configs/p5_holdout.yaml.

## Prepare

Run from home-credit-default-risk with the existing hcdr-research-lgbm-gpu environment.

    python -m hcdr.run_p5_local --prepare

This verifies the raw-data fingerprint and historical experiment files, rebuilds
the 289-column E015 representation, and fits both models on 246,008 development
applications. The original CatBoost and LightGBM settings are used. Categories
for the LightGBM matrix are learned from the development rows.

The command writes a run-specific prepared.json and a local prediction Parquet
file. Holdout labels are selected only during evaluation. The prepared manifest
records source, split, protocol, model, code and prediction fingerprints.

## Evaluate the frozen pair

    python -m hcdr.run_p5_local --evaluate artifacts/experiments/P5-<run-id>/prepared.json

The evaluation binds the locked holdout to the prepared artifact. Subsequent
invocations for the same artifact return the existing result. A recorded access
without an aggregate result leaves the evaluation consumed. The scoring report goes to
reports/audits/ and contains aggregate metrics only.

ROC-AUC is primary. The report also gives AP, Log Loss and Brier, plus a paired
class-stratified 1,000-draw bootstrap and DeLong comparison. Select the equal
blend when the lower bound of its paired 95% bootstrap interval exceeds zero.
Otherwise retain E015 for this protocol. This is a confirmation within the
labelled distribution. The result does not evaluate the official test domain.

The prediction artifact and holdout access record remain local.


## Recorded outcome

Run 20261128T063559827247Z evaluated 61,503 frozen holdout applications with
4,965 positives. ROC-AUC was 0.787852 for E015 and 0.788757 for the equal blend.
The paired delta was +0.000905 with a bootstrap interval of
[-0.000117, +0.001968]. E015 was retained by the preregistered rule.
The [aggregate report](../reports/audits/p5_holdout_summary_20261128T063559827247Z.json)
is the recorded P5 decision.

Feature parity checks used inputs to the original and extracted P4 paths.
Category inputs, feature order and missingness agreed. Two credit-card mean
columns can differ by one Float32 ULP even across repeats of the original path.
The P5 report identifies the exact saved predictions used for evaluation.
The prepared manifest, prediction file and holdout access record reconcile with
that report. The current local implementation and the repository's P5
implementation have different fingerprints from the source in the prepared
manifest. An exact replay from the historical runner source remains unverified.

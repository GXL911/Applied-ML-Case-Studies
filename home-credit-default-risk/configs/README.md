# Configurations

Configuration files are versioned research inputs.

- validation.yaml: proposed split, CV, metrics, and holdout policy;
- data.yaml: expected source files and table-grain hypotheses;
- model_baseline.yaml: initial baseline settings.

Any change to validation or model settings must be tied to an experiment ID or a decision-log entry. Do not edit a historical config after a run; create a new version instead.

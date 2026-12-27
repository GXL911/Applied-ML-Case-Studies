# Source package

Production-relevant and reusable project logic belongs under src/, not only in notebooks.

Planned modules:
- data: loading, schema checks, provenance, audit utilities;
- features: deterministic applicant-level feature construction;
- validation: split manifests, fold-safe transformations, metric helpers;
- models: model factories and training interfaces;
- evaluation: metrics, calibration, error and subgroup analysis;
- inference: final test prediction and submission validation.

Do not add broad feature-generation code until P1 data grain and temporal semantics are understood.

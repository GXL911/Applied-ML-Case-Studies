# Recent active POS obligations on E030

Use the frozen five application folds and E030's existing CPU LightGBM model.
At `(SK_ID_CURR, SK_ID_PREV)` choose the unique latest POS month strictly before
the current application. Select the month before filtering status or amounts.
Keep that row when it is in months −3 through −1, its status is `Active`,
remaining installments are finite and positive, and DPD is finite and
non-negative. All arms use these same rows. A tied latest month has no chosen
row. Do not reach back to an older active row for a closed or incomplete loan.

| Arm | Add to preceding arm | Question |
| --- | --- | --- |
| E030 | Control | Existing representation |
| E038 | Number of selected active loans and age of the freshest snapshot | Does current exposure to recent observed loans matter? |
| E039 | Sum and maximum of remaining installments over the selected loans | Do amounts of remaining installments add information at fixed coverage? |
| E040 | Indicator of positive DPD on any selected loan | Does the sparse exception add information beyond remaining obligations? |

An application without selected loans has count zero and missing values for
the remaining features. Age is measured in relative months. The sum of
installment counts is a count of unpaid scheduled installments across the
selected loans. Its unit is installments. Use only historical POS state.

Evaluate all ordinary pooled OOF AUCs, adjacent and candidate-versus-E030 gaps,
conditional paired DeLong intervals and Holm correction. Also report fold
directions, the two established composition stresses, and cohorts with eligible
POS snapshots and with selected late loans. The latter cohort is small and
serves a descriptive role. Positive paired evidence and consistent direction
across folds and coverage scenarios support an external scoring candidate.
Run `python -m hcdr.run_pos_obligations --workers 5`, or `--resume RUN_DIR`.

[Source field definitions](https://www.kaggle.com/competitions/home-credit-default-risk/data) ·
[Coverage stress](DOMAIN_SENSITIVITY.md)

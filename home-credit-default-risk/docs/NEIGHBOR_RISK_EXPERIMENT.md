# E030 local risk in external-score space

Home Aloan's Phil reports the mean label of 500 nearby training applications
using the three external scores and credit divided by annuity. This experiment
uses those four coordinates in the frozen E030 feature snapshot. The scaling,
missing-value handling and fold isolation below are the local design.

| Arm | Inputs | Question |
| --- | --- | --- |
| E030 | Frozen 294 fields | Existing model |
| E033 | E030 plus the 500th-neighbor distance | Does neighborhood density help? |
| E034 | E033 plus the mean risk label of the same 500 neighbors | Is there additional supervised signal in the same neighborhood? |

Reference and query records must share the same observed external-score mask.
Require at least one observed external score, a finite positive credit/annuity
ratio and 500 eligible references in the mask. Other rows retain missing
outputs. Transform each used coordinate to its empirical midrank in that mask
of the reference split, then measure Euclidean distance. Use an exact KD-tree
and stable source ordering. All neighbor weights are equal. The two new
features share identical support. The distance arm captures support and
geometry without the label average.

For outer validation fold `k`, fit the reference scaler and index on all other
folds and use only their labels. For a row in outer training fold `j`, exclude
both `k` and `j` when fitting the reference. No outer-validation labels are
used to produce the features of either partition. E030 categorical encoding and
the 31-leaf, 1,200-tree model configuration stay fixed.

Use paired pooled OOF AUC and five fold differences for E033−E030, E034−E033
and E034−E030. Report paired DeLong 95% intervals and Holm-adjusted p-values
across the three frozen contrasts. Report observations with an available
neighborhood separately, splitting by at least one missing external score.
Supplement with the already defined two composition stresses. Their assumptions
and interpretation carry over from the earlier audit. Compare the new single
model with the existing best blend as context for the remaining gap. This study
covers development. Official Kaggle scoring supplies any later comparison to
the original winner.

Run `python -m hcdr.run_neighbor_risk --workers 5` from the project folder in
the CPU research environment. The runner saves the fold-local features and ten
fitted prediction checkpoints. Use `--resume` with the same run directory.

[Phil's technical description](https://www.kaggle.com/c/home-credit-default-risk/discussion/64821) ·
[Coverage stress protocol](DOMAIN_SENSITIVITY.md)

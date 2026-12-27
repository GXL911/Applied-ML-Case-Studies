# Fixed heterogeneous blend comparison

Compare the current best Private submission's development scores (equal
average of E030 and K_INST_5_ORDER) with one fixed three-model challenger.
Assign 25% to the saved P4 E018 CatBoost scores and 37.5% to each of the two
existing models. Preserve the five frozen folds and the parent score formats.
Use the development paired AUC difference, conditional DeLong interval, fold
signs and the two previously registered composition stresses. Positive overall
and stress performance with a positive paired interval supports preparing the
challenger for external testing. The comparison uses existing development
scores and no weight search. The previous locked holdout evidence pertains to
a different two-model blend.

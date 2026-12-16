# Experiment registry

One file per online experiment, written **before** the experiment starts and never edited
afterwards. Each records the variants, the user-bucketing salt, the start and end time, the
primary outcome and the stopping rule.

This is not documentation: `scripts/retrain_guard.py` reads this directory at runtime. The guard
refuses to deploy a new model while an experiment is still inside its horizon, so a retrain cannot
silently end an experiment halfway through and invalidate its results.

Pre-registering the outcome and the stopping rule is what stops the analysis turning into a hunt
for whichever metric happens to look good.

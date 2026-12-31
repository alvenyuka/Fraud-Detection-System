"""Time windows shared by every script. PaySim runs from hour 1 to hour 743."""

# Train on steps 1 to SPLIT_STEP, report on the holdout after it (steps 491-743).
SPLIT_STEP = 490

# Three "train up to A, score on A+1 to B" windows used only by src/tune.py. All
# of them end at or before step 350, below every reporting window.
TUNING_SPLITS = [
    (200, 250),
    (250, 300),
    (300, 350),
]

# Expanding-window folds used by src/validate.py: train on steps 1 to A, test on
# A+1 to B. Together they test steps 351 to 743.
FOLDS = [
    (350, 450),
    (450, 550),
    (550, 650),
    (650, 743),
]

# The last fifth of a training period is kept back: for early stopping, calibration and the cut-off
HOLDOUT_STEP_SHARE = 0.2

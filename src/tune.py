"""Choose the XGBoost settings with 40 Optuna trials on hours 1 to 350, before any reported result.

Each trial is scored by its average PR-AUC over three windows. Early stopping sets the number of trees,
and the winning trial's median is saved.

    python src/tune.py --data data/PS_20174392719_1491204439457_log.csv --trials 40
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from config import HOLDOUT_STEP_SHARE, TUNING_SPLITS  # noqa: E402
from features import FEATURE_COLS, engineer_features, load_and_filter  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)  # keep Optuna's own logs quiet, we log ourselves below

INNER_VALIDATION_SHARE = HOLDOUT_STEP_SHARE  # last fifth of each window's training steps drives early stopping

BEST_PARAMS_PATH = Path(__file__).parent.parent / "model" / "best_params.json"


def suggest_hyperparameters(trial: optuna.Trial) -> dict:
    """One set of settings to try. Early stopping decides the real number of trees."""
    return {
        "n_estimators": 500,
        "max_depth": trial.suggest_int("max_depth", 4, 9),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 2, 30, log=True),
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": 4,  # fixed, so row subsampling reproduces on any machine
        "verbosity": 0,
        "early_stopping_rounds": 30,
    }


def score_one_trial(params: dict, df, trial: optuna.Trial | None = None) -> float:
    """Average PR-AUC over the three tuning windows. The median number of trees is stored on the trial."""
    window_scores, tree_counts = [], []
    for train_end_step, window_end_step in TUNING_SPLITS:
        train_window = df[df["step"] <= train_end_step]
        test_window = df[(df["step"] > train_end_step) & (df["step"] <= window_end_step)]

        if test_window["isFraud"].sum() == 0:
            continue  # skip a window with no fraud cases, nothing to score

        cut = train_end_step - int(train_end_step * INNER_VALIDATION_SHARE)
        fit_part = train_window[train_window["step"] <= cut]
        val_part = train_window[train_window["step"] > cut]
        X_fit, y_fit = fit_part[FEATURE_COLS], fit_part["isFraud"]
        X_val, y_val = val_part[FEATURE_COLS], val_part["isFraud"]
        X_test, y_test = test_window[FEATURE_COLS], test_window["isFraud"]

        model = XGBClassifier(**params)
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

        # predict_proba uses the best iteration found by early stopping.
        predicted_probs = model.predict_proba(X_test)[:, 1]
        window_scores.append(average_precision_score(y_test, predicted_probs))
        tree_counts.append(int(model.best_iteration) + 1)

    if trial is not None and tree_counts:
        trial.set_user_attr("n_estimators", int(np.median(tree_counts)))
        trial.set_user_attr("tree_counts", tree_counts)
    return float(np.mean(window_scores)) if window_scores else 0.0


def tune(data_path: str, n_trials: int, out_path: str) -> None:
    """Run the search and save the best settings."""
    df = load_and_filter(data_path)
    df = engineer_features(df)

    # Only the steps the tuning windows cover are kept; nothing after step 350.
    training_period = df[df["step"] <= TUNING_SPLITS[-1][1]]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    log.info("Starting hyperparameter search: %d trials over %d rows ...", n_trials, len(training_period))

    def run_trial(trial):
        return score_one_trial(suggest_hyperparameters(trial), training_period, trial)

    study.optimize(
        run_trial,
        n_trials=n_trials,
        show_progress_bar=False,
    )

    log.info("Best average PR-AUC across the 3 tuning windows: %.4f", study.best_value)
    log.info("Best settings found: %s", study.best_params)

    best_params = dict(study.best_params)
    # The final training run has no early-stopping set, so it ships the tree
    # count the winning trial was actually scored with.
    best_params["n_estimators"] = study.best_trial.user_attrs["n_estimators"]
    log.info(
        "Early-stopped tree counts per window: %s -> shipping the median, %d",
        study.best_trial.user_attrs["tree_counts"], best_params["n_estimators"],
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(best_params, indent=2))
    log.info("Saved tuned settings -> %s (train.py will pick these up automatically)", out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune XGBoost hyperparameters for the fraud classifier.")
    p.add_argument("--data", required=True, metavar="CSV", help="Path to PaySim CSV.")
    p.add_argument("--trials", type=int, default=40, help="Number of hyperparameter combinations to try (default: 40).")
    p.add_argument(
        "--out",
        default=str(BEST_PARAMS_PATH),
        metavar="JSON",
        help="Where to save the best settings found.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tune(args.data, args.trials, args.out)

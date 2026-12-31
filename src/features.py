"""Load PaySim, build the five inputs, split off the calibration hours and choose the cut-off."""

import logging

import numpy as np
import pandas as pd

from config import HOLDOUT_STEP_SHARE

log = logging.getLogger(__name__)

# Same cost framework used throughout this project: a missed fraud (false
# negative) costs far more than a false alarm (false positive).
COST_PER_MISSED_FRAUD = 1000
COST_PER_FALSE_ALARM = 10

ACTIVE_TYPES = {"TRANSFER", "CASH_OUT"}

# The raw balances are left out, because the first model learned "the balance is now zero" from them.
# orig_drain_ratio still carries part of that signal. See docs/TECHNICAL_NOTES.md.
FEATURE_COLS = [
    "amount",
    "orig_balance_discrepancy",
    "dest_balance_discrepancy",
    "orig_drain_ratio",
    "dest_amount_ratio",
]


def load_and_filter(path: str) -> pd.DataFrame:
    """Load PaySim CSV and keep only fraud-active transaction types."""
    log.info("Loading %s ...", path)
    df = pd.read_csv(path)
    n_loaded = len(df)
    log.info("Loaded %d rows", n_loaded)
    df = df[df["type"].isin(ACTIVE_TYPES)].copy()
    log.info("After type filter: %d rows (%.1f%% kept)", len(df), 100 * len(df) / max(n_loaded, 1))
    return df


def split_off_latest_steps(train_df: pd.DataFrame, share: float = HOLDOUT_STEP_SHARE):
    """Split a training period into an earlier part to learn from and its last fifth to calibrate on."""
    first = int(train_df["step"].min())
    last = int(train_df["step"].max())
    cut = last - int((last - first + 1) * share)
    fit_df = train_df[train_df["step"] <= cut]
    calibration_df = train_df[train_df["step"] > cut]
    if calibration_df["isFraud"].sum() == 0 or fit_df["isFraud"].sum() == 0:
        raise ValueError(f"steps {first}-{last} split at {cut} leave one side without fraud")
    return fit_df, calibration_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add four inputs. When money moves correctly, the sender's balance falls by the amount and the
    recipient's rises by it, so both discrepancies are 0."""
    df = df.copy()

    df["orig_balance_discrepancy"] = (
        df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    )
    df["dest_balance_discrepancy"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )

    eps = 1e-8
    df["orig_drain_ratio"] = df["amount"] / (df["oldbalanceOrg"] + eps)
    df["dest_amount_ratio"] = df["amount"] / (df["oldbalanceDest"] + eps)

    return df


def pick_best_threshold(y_true: np.ndarray, predicted_probs: np.ndarray) -> float:
    """Try every cut-off and keep the cheapest. On a tie, keep the highest, which stops fewer people.
    Give this the calibration rows, never the test rows."""
    candidate_thresholds = np.unique(np.concatenate([predicted_probs, [0.0, 1.0]]))
    best_threshold = 0.5
    lowest_cost = np.inf

    for threshold in candidate_thresholds:
        predicted_fraud = (predicted_probs >= threshold).astype(int)
        missed_fraud_count = int(((predicted_fraud == 0) & (y_true == 1)).sum())
        false_alarm_count = int(((predicted_fraud == 1) & (y_true == 0)).sum())
        total_cost = COST_PER_MISSED_FRAUD * missed_fraud_count + COST_PER_FALSE_ALARM * false_alarm_count
        if total_cost <= lowest_cost:
            lowest_cost = total_cost
            best_threshold = threshold

    return float(best_threshold)

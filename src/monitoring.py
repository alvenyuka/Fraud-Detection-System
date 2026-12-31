"""Check whether later data still looks like the training data, using PSI.

PSI below 0.10 is stable, 0.10 to 0.25 is worth watching, and 0.25 or more needs a closer look.
There is no live traffic, so PaySim's later hours stand in for it.

    python src/monitoring.py --data data/PS_20174392719_1491204439457_log.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import SPLIT_STEP  # noqa: E402
from features import engineer_features, load_and_filter  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

WINDOW_SIZE_STEPS = 50  # roughly 2 days of PaySim time per window
N_BINS = 10

# The four inputs worked out from the balances
MONITORED_FEATURES = [
    "orig_balance_discrepancy",
    "dest_balance_discrepancy",
    "orig_drain_ratio",
    "dest_amount_ratio",
]

DASHBOARD_DATA_DIR = Path(__file__).parent.parent / "dashboard" / "data"


def calculate_psi(reference_values: np.ndarray, current_values: np.ndarray, n_bins: int = N_BINS) -> float:
    """Compare two samples of one input. Cut the reference into ten equal groups, then add up how far the
    current sample's share of each group has moved. 0 means no change."""
    bin_edges = np.unique(np.quantile(reference_values, np.linspace(0, 1, n_bins + 1)))
    if len(bin_edges) < 3:
        return 0.0  # feature barely varies, nothing meaningful to compare

    # Open the first and last bin so values outside the reference range still get counted.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    reference_counts, _ = np.histogram(reference_values, bins=bin_edges)
    current_counts, _ = np.histogram(current_values, bins=bin_edges)

    # The floor of 1e-6 stops an empty bin from causing a division by zero or log(0).
    reference_fraction = np.maximum(reference_counts / max(len(reference_values), 1), 1e-6)
    current_fraction = np.maximum(current_counts / max(len(current_values), 1), 1e-6)

    difference = current_fraction - reference_fraction
    log_ratio = np.log(current_fraction / reference_fraction)
    psi = np.sum(difference * log_ratio)
    return float(psi)


def verdict(psi: float) -> str:
    """Common rule-of-thumb reading of a PSI value: stable below 0.1, significant shift from 0.25."""
    if psi >= 0.25:
        return "significant shift"
    if psi >= 0.1:
        return "moderate shift"
    return "stable"


def log_worst_psi(psi_table: pd.DataFrame) -> None:
    """Log the highest PSI reached by each feature in `psi_table`, with its verdict."""
    worst_per_feature = psi_table.groupby("feature")["psi"].max().round(4)
    for feature, worst_psi in worst_per_feature.items():
        log.info("  %-28s worst PSI=%.4f (%s)", feature, worst_psi, verdict(worst_psi))


def monitor(data_path: str) -> None:
    """PSI for each input in every 50-hour window, against the training hours."""
    df = load_and_filter(data_path)
    df = engineer_features(df)

    min_step = int(df["step"].min())
    max_step = int(df["step"].max())
    window_start_steps = list(range(min_step, max_step, WINDOW_SIZE_STEPS))
    log.info(
        "Splitting steps %d-%d into %d windows of %d steps each ...",
        min_step, max_step, len(window_start_steps), WINDOW_SIZE_STEPS,
    )

    # The reference is the shipped model's training window.
    reference_window = df[df["step"] <= SPLIT_STEP]
    log.info("Reference window: steps %d-%d (%d rows)", min_step, SPLIT_STEP, len(reference_window))

    psi_rows = []
    for window_start in window_start_steps:
        window_end = window_start + WINDOW_SIZE_STEPS
        current_window = df[(df["step"] >= window_start) & (df["step"] < window_end)]
        if len(current_window) == 0:
            continue

        for feature in MONITORED_FEATURES:
            drift_score = calculate_psi(reference_window[feature].to_numpy(), current_window[feature].to_numpy())
            psi_rows.append({
                "window_start_step": window_start,
                "window_end_step": window_end,
                "feature": feature,
                "psi": round(drift_score, 4),
                "n_rows": len(current_window),
            })

    psi_timeline = pd.DataFrame(psi_rows)
    DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DASHBOARD_DATA_DIR / "psi_timeline.csv"
    psi_timeline.to_csv(output_path, index=False)

    log.info("Highest PSI reached per feature across the whole time span:")
    log_worst_psi(psi_timeline)

    after_training = psi_timeline[psi_timeline["window_start_step"] > SPLIT_STEP]
    log.info("Highest PSI per feature in windows starting after step %d (unseen by the model):", SPLIT_STEP)
    log_worst_psi(after_training)

    log.info("Drift monitoring timeline written -> %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PSI drift monitoring for the fraud classifier's features.")
    parser.add_argument("--data", required=True, metavar="CSV", help="Path to PaySim CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    monitor(args.data)

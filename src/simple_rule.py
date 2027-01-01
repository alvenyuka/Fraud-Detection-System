"""Compare two simple checks with the trained model, on the hours after 490.

Check 1: the transfer sends the sender's whole balance.
Check 2: the transfer sends exactly 10 million, the largest fraud in the earlier hours, and the sender has that much.

Both checks use only what is known before the money moves. The script also asks what happens if a
thief leaves a little money behind, by changing the amounts of the later frauds.

    python src/simple_rule.py --data data/PS_20174392719_1491204439457_log.csv

Writes outputs/simple_rule_results.json, figures/caught_by_method.png and figures/thief_leaves_some.png.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from business_impact import screening_outcome  # noqa: E402
from config import FOLDS, SPLIT_STEP  # noqa: E402
from features import FEATURE_COLS, engineer_features, load_and_filter, pick_best_threshold, split_off_latest_steps  # noqa: E402
from train import load_xgb_params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "xgb_fraud_model.pkl"

LARGEST_TRANSFER = 10_000_000  # the largest fraud in hours 1 to 490; 161 frauds there are for exactly this
WIDER_SHARE = 0.95             # a round number picked for illustration, not tuned
SHARES_LEFT = [0, 0.001, 0.01, 0.04, 0.06, 0.10]

# What the checks could also know: nothing here needs the balances after the transfer
BEFORE_COLS = ["amount", "oldbalanceOrg", "oldbalanceDest", "orig_drain_ratio", "dest_amount_ratio"]


def sends_everything(transfers):
    return transfers["amount"] == transfers["oldbalanceOrg"]


def sends_the_maximum(transfers):
    return (transfers["amount"] == LARGEST_TRANSFER) & (transfers["oldbalanceOrg"] >= LARGEST_TRANSFER)


def two_checks(transfers):
    return sends_everything(transfers) | sends_the_maximum(transfers)


def balance_covers_it(transfers):
    return transfers["amount"] <= transfers["oldbalanceOrg"]


def wider_check(transfers, share=WIDER_SHARE):
    """Flag a transfer the balance covers, if it sends nearly all of the balance (or nearly 10 million)."""
    limit = transfers["oldbalanceOrg"].clip(upper=LARGEST_TRANSFER)
    return balance_covers_it(transfers) & (transfers["amount"] >= share * limit)


def model_flags(transfers, saved_model, columns=FEATURE_COLS, round_to_cents=False):
    inputs = engineer_features(transfers)
    if round_to_cents:
        for column in ["orig_balance_discrepancy", "dest_balance_discrepancy"]:
            inputs[column] = inputs[column].round(2)
    scores = saved_model["model"].predict_proba(inputs[columns])[:, 1]
    return scores >= saved_model["operating_threshold"]


def train_model(earlier, columns):
    """Train as src/train.py does, on the columns given."""
    learn, adjust = split_off_latest_steps(engineer_features(earlier))
    trees = XGBClassifier(**load_xgb_params())
    trees.fit(learn[columns], learn["isFraud"])
    model = CalibratedClassifierCV(FrozenEstimator(trees), method="isotonic")
    model.fit(adjust[columns], adjust["isFraud"])
    cut_off = pick_best_threshold(adjust["isFraud"].to_numpy(), model.predict_proba(adjust[columns])[:, 1])
    return {"model": model, "operating_threshold": cut_off}


def leave_some_behind(frauds, share_left):
    """The same frauds, but each amount is a little smaller. Balances that never changed stay as they are.

    Everything is rounded to the cent, as in the PaySim file."""
    changed = frauds.copy()
    changed["amount"] = (frauds["amount"] * (1 - share_left)).round(2)
    kept_back = frauds["amount"] - changed["amount"]
    sender_recorded = frauds["newbalanceOrig"] != frauds["oldbalanceOrg"]
    changed.loc[sender_recorded, "newbalanceOrig"] = (changed["oldbalanceOrg"] - changed["amount"]).round(2)[sender_recorded]
    recipient_recorded = changed["newbalanceDest"] != changed["oldbalanceDest"]
    changed.loc[recipient_recorded, "newbalanceDest"] = (changed["newbalanceDest"] - kept_back).round(2)[recipient_recorded]
    return changed


def compare(transfers, saved_model, before_model):
    """Frauds caught and honest transfers stopped by each method."""
    methods = {
        "PaySim's own flag": transfers["isFlaggedFraud"] == 1,
        "Whole balance only": sends_everything(transfers),
        "Two checks": two_checks(transfers),
        "Trained model": model_flags(transfers, saved_model),
        "Trained model, gaps rounded": model_flags(transfers, saved_model, round_to_cents=True),
        "Model on before-transfer numbers": model_flags(transfers, before_model, BEFORE_COLS),
        "Wider check": wider_check(transfers),
    }
    outcomes = {}
    for name, flags in methods.items():
        outcomes[name] = screening_outcome(flags, transfers["isFraud"] == 1, transfers["amount"])
        moved_money = (transfers["isFraud"] == 1) & (transfers["amount"] > 0)
        outcomes[name]["frauds_caught_that_moved_money"] = int((flags & moved_money).sum())
    return outcomes


def thieves_who_leave_some(transfers, saved_model, before_model):
    frauds = transfers[(transfers["isFraud"] == 1) & (transfers["amount"] > 0)]
    rows = []
    for share_left in SHARES_LEFT:
        changed = leave_some_behind(frauds, share_left)
        rows.append({
            "share_left": share_left,
            "frauds": len(changed),
            "Two checks": int(two_checks(changed).sum()),
            "Trained model": int(model_flags(changed, saved_model).sum()),
            "Trained model, gaps rounded": int(model_flags(changed, saved_model, round_to_cents=True).sum()),
            "Model on before-transfer numbers": int(model_flags(changed, before_model, BEFORE_COLS).sum()),
            "Wider check": int(wider_check(changed).sum()),
        })
    return rows


def checks_by_period(transfers):
    """The two checks in the same four periods used to test the model over time."""
    rows = []
    for train_end, test_end in FOLDS:
        period = transfers[(transfers["step"] > train_end) & (transfers["step"] <= test_end)]
        is_fraud = period["isFraud"] == 1
        flags = two_checks(period)
        rows.append({"hours": f"{train_end + 1}-{test_end}", "frauds": int(is_fraud.sum()),
                     "caught": int((flags & is_fraud).sum()), "false_alarms": int((flags & ~is_fraud).sum())})
    return rows


def draw_caught(outcomes, path):
    names = ["PaySim's own flag", "Whole balance only", "Two checks", "Trained model"]
    figure, axis = plt.subplots(figsize=(9, 3.6))
    for position, name in enumerate(names):
        caught = outcomes[name]["frauds_caught"]
        frauds = caught + outcomes[name]["frauds_missed"]
        alarms = outcomes[name]["honest_transactions_frozen"]
        axis.barh(position, caught, color="#1f5f8b" if name == "Two checks" else "#9dbdd3")
        axis.text(caught + 30, position, f"{caught:,} caught, {alarms} false alarms", va="center", fontsize=10)
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_xlim(0, frauds * 1.4)
    axis.set_xticks([])
    axis.set_title(f"Frauds caught, out of {frauds:,} in the later hours", loc="left", fontsize=12)
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def caught_percent(rows, share_left, names):
    percents = []
    for row in rows:
        if row["share_left"] == share_left:
            for name in names:
                percents.append(100 * row[name] / row["frauds"])
    return percents


def draw_thief_leaves_some(rows, path):
    names = ["Two checks", "Trained model", "Wider check"]
    bars = [(0, "Takes everything", "#9dbdd3"), (0.01, "Leaves 1% behind", "#b3541e"), (0.10, "Leaves 10% behind", "#5e2a0e")]
    figure, axis = plt.subplots(figsize=(9.5, 3.9))
    for i, (share_left, label, color) in enumerate(bars):
        for position, percent in enumerate(caught_percent(rows, share_left, names)):
            place = position + (i - 1) * 0.27
            axis.bar(place, percent, 0.25, color=color, label=label if position == 0 else None)
            axis.text(place, percent + 2, f"{percent:.1f}%" if percent > 99 else f"{percent:.0f}%", ha="center", fontsize=9.5)
    axis.set_xticks(range(len(names)), ["Two checks", "Trained model", "Wider check\n(95% of the balance or more)"])
    axis.set_yticks([])
    axis.set_ylim(0, 112)
    axis.set_title("Frauds caught when the thief changes one habit", loc="left", fontsize=12)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Compare two simple checks with the trained model.")
    parser.add_argument("--data", required=True, metavar="CSV", help="Path to PaySim CSV.")
    args = parser.parse_args()

    saved_model = joblib.load(MODEL_PATH)
    transfers = load_and_filter(args.data)
    earlier = transfers[transfers["step"] <= SPLIT_STEP]
    later = transfers[transfers["step"] > SPLIT_STEP]
    earlier_fraud = earlier["isFraud"] == 1
    honest_later = later[later["isFraud"] == 0]
    before_model = train_model(earlier, BEFORE_COLS)

    results = {
        "earlier_hours": {
            "frauds": int(earlier_fraud.sum()),
            "honest": int((~earlier_fraud).sum()),
            "largest_fraud": float(earlier.loc[earlier_fraud, "amount"].max()),
            "frauds_at_the_maximum": int((sends_the_maximum(earlier) & earlier_fraud).sum()),
            "two_checks_caught": int((two_checks(earlier) & earlier_fraud).sum()),
            "two_checks_false_alarms": int((two_checks(earlier) & ~earlier_fraud).sum()),
            "honest_the_balance_covers": int((balance_covers_it(earlier) & ~earlier_fraud).sum()),
            "wider_check_false_alarms": int((wider_check(earlier) & ~earlier_fraud).sum()),
        },
        "later_hours": {
            "transfers": len(later),
            "honest": len(honest_later),
            "honest_the_balance_covers": int(balance_covers_it(honest_later).sum()),
            "zero_amount_frauds": int(((later["isFraud"] == 1) & (later["amount"] == 0)).sum()),
            "methods": compare(later, saved_model, before_model),
        },
        "two_checks_by_period": checks_by_period(transfers),
        "thief_leaves_some": thieves_who_leave_some(later, saved_model, before_model),
    }
    (ROOT / "outputs" / "simple_rule_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    plt.switch_backend("Agg")  # save the charts without opening a window
    draw_caught(results["later_hours"]["methods"], ROOT / "figures" / "caught_by_method.png")
    draw_thief_leaves_some(results["thief_leaves_some"], ROOT / "figures" / "thief_leaves_some.png")


if __name__ == "__main__":
    main()

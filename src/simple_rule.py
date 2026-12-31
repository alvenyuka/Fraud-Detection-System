"""Compare two simple checks with the trained model, on the hours after 490.

Check 1: the transfer sends the sender's whole balance.
Check 2: the transfer sends exactly 10 million, the most PaySim allows, and the sender has that much.

Both checks use only what is known before the money moves. The script also asks what happens if a
thief leaves a little money behind, by changing the amounts of the later frauds.

    python src/simple_rule.py --data data/PS_20174392719_1491204439457_log.csv

Writes outputs/simple_rule_results.json, figures/caught_by_method.png and figures/one_percent_left.png.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from business_impact import screening_outcome  # noqa: E402
from config import FOLDS, SPLIT_STEP  # noqa: E402
from features import FEATURE_COLS, engineer_features, load_and_filter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "xgb_fraud_model.pkl"

LARGEST_TRANSFER = 10_000_000  # the largest fraud in hours 1 to 490; 161 frauds there are for exactly this
WIDER_SHARE = 0.95             # the wider check flags 95% or more of the balance
SHARES_LEFT = [0, 0.001, 0.01, 0.05, 0.10]


def sends_everything(transfers):
    return transfers["amount"] == transfers["oldbalanceOrg"]


def sends_the_maximum(transfers):
    return (transfers["amount"] == LARGEST_TRANSFER) & (transfers["oldbalanceOrg"] >= LARGEST_TRANSFER)


def two_checks(transfers):
    return sends_everything(transfers) | sends_the_maximum(transfers)


def wider_check(transfers, share=WIDER_SHARE):
    """Flag a transfer that sends nearly all the sender could send, not only exactly all of it."""
    could_send = transfers["oldbalanceOrg"].clip(upper=LARGEST_TRANSFER)
    has_enough = transfers["amount"] <= transfers["oldbalanceOrg"]
    return has_enough & (transfers["amount"] >= share * could_send)


def model_flags(transfers, saved_model):
    scores = saved_model["model"].predict_proba(engineer_features(transfers)[FEATURE_COLS])[:, 1]
    return scores >= saved_model["operating_threshold"]


def leave_some_behind(frauds, share_left):
    """The same frauds, but the thief takes a little less. The recipient gets less too, where that was recorded."""
    changed = frauds.copy()
    kept_back = changed["amount"] * share_left
    changed["amount"] = changed["amount"] - kept_back
    changed["newbalanceOrig"] = changed["oldbalanceOrg"] - changed["amount"]
    recipient_recorded = changed["newbalanceDest"] != changed["oldbalanceDest"]
    changed.loc[recipient_recorded, "newbalanceDest"] -= kept_back[recipient_recorded]
    return changed


def compare(transfers, saved_model):
    """Frauds caught and honest transfers stopped by each method."""
    methods = {
        "PaySim's own flag": transfers["isFlaggedFraud"] == 1,
        "Whole balance only": sends_everything(transfers),
        "Two checks": two_checks(transfers),
        "Trained model": model_flags(transfers, saved_model),
        "Wider check": wider_check(transfers),
    }
    outcomes = {}
    for name, flags in methods.items():
        outcomes[name] = screening_outcome(flags, transfers["isFraud"] == 1, transfers["amount"])
    return outcomes


def thieves_who_leave_some(transfers, saved_model):
    frauds = transfers[(transfers["isFraud"] == 1) & (transfers["amount"] > 0)]
    rows = []
    for share_left in SHARES_LEFT:
        changed = leave_some_behind(frauds, share_left)
        rows.append({
            "share_left": share_left,
            "frauds": len(changed),
            "Two checks": int(two_checks(changed).sum()),
            "Trained model": int(model_flags(changed, saved_model).sum()),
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


def draw_one_percent_left(rows, path):
    names = ["Two checks", "Trained model", "Wider check"]
    figure, axis = plt.subplots(figsize=(9, 3.9))
    for shift, share_left, color, label in [(-0.2, 0, "#9dbdd3", "Takes everything"), (0.2, 0.01, "#b3541e", "Leaves 1% behind")]:
        for row in rows:
            if row["share_left"] != share_left:
                continue
            for position, name in enumerate(names):
                caught = 100 * row[name] / row["frauds"]
                axis.bar(position + shift, caught, 0.38, color=color, label=label if position == 0 else None)
                text = "99.9%" if 99.5 <= caught < 100 else f"{caught:.0f}%"
                axis.text(position + shift, caught + 2, text, ha="center", fontsize=10)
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

    results = {
        "earlier_hours": {
            "frauds": int(earlier_fraud.sum()),
            "honest": int((~earlier_fraud).sum()),
            "largest_fraud": float(earlier.loc[earlier_fraud, "amount"].max()),
            "frauds_at_the_maximum": int((sends_the_maximum(earlier) & earlier_fraud).sum()),
            "two_checks_caught": int((two_checks(earlier) & earlier_fraud).sum()),
            "two_checks_false_alarms": int((two_checks(earlier) & ~earlier_fraud).sum()),
        },
        "later_hours": {
            "transfers": len(later),
            "honest": int((later["isFraud"] == 0).sum()),
            "zero_amount_frauds": int(((later["isFraud"] == 1) & (later["amount"] == 0)).sum()),
            "methods": compare(later, saved_model),
        },
        "two_checks_by_period": checks_by_period(transfers),
        "thief_leaves_some": thieves_who_leave_some(later, saved_model),
    }
    (ROOT / "outputs" / "simple_rule_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    plt.switch_backend("Agg")  # save the charts without opening a window
    draw_caught(results["later_hours"]["methods"], ROOT / "figures" / "caught_by_method.png")
    draw_one_percent_left(results["thief_leaves_some"], ROOT / "figures" / "one_percent_left.png")


if __name__ == "__main__":
    main()

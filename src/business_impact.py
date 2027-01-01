"""Work out how much fraud money the model flags on the later hours, and how many honest transfers it stops.

Writes dashboard/data/business_impact.json and figures/fraud_value_stopped.png, which the live page shows.

    python src/business_impact.py --data data/PS_20174392719_1491204439457_log.csv
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURE_COLS, engineer_features, load_and_filter  # noqa: E402
from train import SPLIT_STEP, time_based_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "xgb_fraud_model.pkl"
COMPARISON_THRESHOLD = 0.5


def screening_outcome(flagged, is_fraud, amount) -> dict:
    """Value of fraud stopped and let through, and honest transactions frozen, for one screen."""
    flagged = np.asarray(flagged, dtype=bool)
    is_fraud = np.asarray(is_fraud, dtype=bool)
    amount = np.asarray(amount, dtype=float)

    # Each mask is True for the rows in that group.
    fraud_caught = flagged & is_fraud
    fraud_missed = ~flagged & is_fraud
    honest_frozen = flagged & ~is_fraud

    total_fraud_value = float(amount[is_fraud].sum())
    stopped = float(amount[fraud_caught].sum())

    if total_fraud_value:
        share_stopped = stopped / total_fraud_value
    else:
        share_stopped = 0.0

    return {
        "frauds_caught": int(fraud_caught.sum()),
        "frauds_missed": int(fraud_missed.sum()),
        "fraud_value_stopped": stopped,
        "fraud_value_missed": total_fraud_value - stopped,
        "share_of_fraud_value_stopped": share_stopped,
        "honest_transactions_frozen": int(honest_frozen.sum()),
        "honest_value_frozen": float(amount[honest_frozen].sum()),
    }


def fraud_by_type(test_df) -> dict:
    """Count and value of the later frauds, by type of transaction."""
    fraud_rows = test_df[test_df["isFraud"] == 1]
    total_frauds = int(len(fraud_rows))
    total_value = float(fraud_rows["amount"].sum())

    breakdown = {}
    for txn_type in ("TRANSFER", "CASH_OUT"):
        type_rows = fraud_rows[fraud_rows["type"] == txn_type]
        frauds = int(len(type_rows))
        value = float(type_rows["amount"].sum())
        if total_frauds:
            share_of_frauds = frauds / total_frauds
        else:
            share_of_frauds = 0.0
        if total_value:
            share_of_value = value / total_value
        else:
            share_of_value = 0.0
        dest_untouched = bool((type_rows["oldbalanceDest"] == 0).all() and (type_rows["newbalanceDest"] == 0).all())
        breakdown[txn_type] = {
            "frauds": frauds,
            "fraud_value": value,
            "share_of_frauds": share_of_frauds,
            "share_of_fraud_value": share_of_value,
            "dest_balance_always_zero": dest_untouched,
        }
    return breakdown


def linked_transfer_cashout_accounts(test_df) -> int:
    """How many accounts receive a fraud transfer and then send a fraud cash-out."""
    fraud_rows = test_df[test_df["isFraud"] == 1]
    transfer_rows = fraud_rows[fraud_rows["type"] == "TRANSFER"]
    cash_out_rows = fraud_rows[fraud_rows["type"] == "CASH_OUT"]
    transfer_dest_accounts = set(transfer_rows["nameDest"])
    cash_out_orig_accounts = set(cash_out_rows["nameOrig"])
    return len(transfer_dest_accounts & cash_out_orig_accounts)


def at_prevalence(outcome: dict, n_honest: int, prevalence: float, per: int = 1_000_000) -> dict:
    """What the same catch and false-alarm rates would give for a million transfers at another fraud rate."""
    frauds = per * prevalence
    catch_rate = outcome["frauds_caught"] / (outcome["frauds_caught"] + outcome["frauds_missed"])
    false_alarm_rate = outcome["honest_transactions_frozen"] / n_honest
    caught = catch_rate * frauds
    false_alarms = false_alarm_rate * (per - frauds)
    if caught + false_alarms:
        precision = caught / (caught + false_alarms)
    else:
        precision = 0.0
    return {
        "per_transactions": per,
        "fraud_rate": prevalence,
        "frauds": frauds,
        "frauds_caught": caught,
        "false_alarms": false_alarms,
        "precision": precision,
    }


def break_even(lower: dict, higher: dict) -> dict:
    """What the lower of two cut-offs gains and costs, and the cost per wrongly stopped customer where they match."""
    extra_value = lower["fraud_value_stopped"] - higher["fraud_value_stopped"]
    extra_frozen = lower["honest_transactions_frozen"] - higher["honest_transactions_frozen"]
    # With no extra freezes there is no cost per freeze to work out.
    if extra_frozen > 0:
        cost_per_freeze = extra_value / extra_frozen
    else:
        cost_per_freeze = None
    return {
        "extra_frauds_caught": lower["frauds_caught"] - higher["frauds_caught"],
        "extra_fraud_value_stopped": extra_value,
        "extra_honest_frozen": extra_frozen,
        "break_even_cost_per_freeze": cost_per_freeze,
    }


def plot(results: dict, path: Path, n_transactions: int) -> None:
    """Bar chart of fraud value stopped and let through by each screening method on the holdout, saved to `path`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    stopped = []
    missed = []
    for name in names:
        stopped.append(results[name]["fraud_value_stopped"] / 1e9)
        missed.append(results[name]["fraud_value_missed"] / 1e9)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(names, stopped, color="#2b6cb0", label="Fraud value frozen")
    ax.barh(names, missed, left=stopped, color="#c53030", label="Fraud value let through")
    for i, name in enumerate(names):
        r = results[name]
        label = f"{r['share_of_fraud_value_stopped']:.2%} frozen, {r['honest_transactions_frozen']:,} honest frozen"
        ax.text(stopped[i] + missed[i] + 0.05, i, label, va="center", fontsize=9, color="#2d3748")
    ax.set_xlabel("Billions of PaySim simulated units")
    ax.set_xlim(0, (stopped[0] + missed[0]) * 1.9)
    ax.invert_yaxis()
    ax.set_title(f"Fraud value on the {n_transactions:,}-transaction holdout, by screening method",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Score the holdout with the shipped model and write the business-impact JSON and chart."""
    parser = argparse.ArgumentParser(description="Business impact of the shipped model on the holdout.")
    parser.add_argument("--data", required=True, metavar="CSV", help="Path to PaySim CSV.")
    args = parser.parse_args()

    artifact = joblib.load(MODEL_PATH)
    threshold = float(artifact["operating_threshold"])
    df = engineer_features(load_and_filter(args.data))
    _, test = time_based_split(df, SPLIT_STEP)
    probs = artifact["model"].predict_proba(test[FEATURE_COLS])[:, 1]
    fraud = test["isFraud"].to_numpy()
    amount = test["amount"].to_numpy()

    operating_key = f"Model, threshold {threshold:.4f}"
    comparison_key = f"Model, threshold {COMPARISON_THRESHOLD}"
    results = {
        "No screening": screening_outcome(np.zeros(len(test), bool), fraud, amount),
        "isFlaggedFraud flag": screening_outcome(test["isFlaggedFraud"].to_numpy() == 1, fraud, amount),
        operating_key: screening_outcome(probs >= threshold, fraud, amount),
        comparison_key: screening_outcome(probs >= COMPARISON_THRESHOLD, fraud, amount),
    }

    # Work out which of the two model thresholds is the lower one.
    if threshold <= COMPARISON_THRESHOLD:
        lower_t, lower_key = threshold, operating_key
        higher_t, higher_key = COMPARISON_THRESHOLD, comparison_key
    else:
        lower_t, lower_key = COMPARISON_THRESHOLD, comparison_key
        higher_t, higher_key = threshold, operating_key

    trade_off = {"lower_threshold": lower_t, "higher_threshold": higher_t}
    trade_off.update(break_even(results[lower_key], results[higher_key]))

    real_rate = float(df["isFraud"].mean())  # TRANSFER and CASH_OUT, every step
    n_honest = int((fraud == 0).sum())
    realistic = at_prevalence(results[operating_key], n_honest, real_rate)
    type_split = fraud_by_type(test)
    linked_accounts = linked_transfer_cashout_accounts(test)
    out = ROOT / "dashboard" / "data" / "business_impact.json"
    out.write_text(json.dumps({
        "population": f"{len(test):,} TRANSFER and CASH_OUT transactions after step {SPLIT_STEP}",
        "n_transactions": int(len(test)),
        "currency": "PaySim simulated units; a fraud's value is its transaction amount",
        "operating_threshold": threshold,
        "comparison_threshold": COMPARISON_THRESHOLD,
        "results": results,
        "lower_vs_higher_threshold": trade_off,
        "precision_at_real_fraud_rate": realistic,
        "fraud_by_type": type_split,
        "linked_transfer_cashout_accounts": linked_accounts,
    }, indent=2))
    (ROOT / "figures").mkdir(exist_ok=True)
    # The chart leaves out "No screening": its bar would dwarf the others.
    chart_results = {}
    for name in results:
        if name != "No screening":
            chart_results[name] = results[name]
    plot(chart_results, ROOT / "figures" / "fraud_value_stopped.png", len(test))
    print(pd.DataFrame(results).T.to_string())
    print()
    print(f"Lower threshold {lower_t:.4f} against higher threshold {higher_t:.4f}:")
    print(f"  extra frauds caught        {trade_off['extra_frauds_caught']:,}")
    print(f"  extra fraud value stopped  {trade_off['extra_fraud_value_stopped']:,.2f} units")
    print(f"  extra honest customers frozen {trade_off['extra_honest_frozen']:,}")
    be = trade_off["break_even_cost_per_freeze"]
    if be is not None:
        print(f"  break_even_cost_per_freeze {be:,.2f} units")
    else:
        print("  break_even_cost_per_freeze undefined (no extra freezes)")
    print(f"At the whole-simulation fraud rate ({real_rate:.2%}), per million screened transactions: "
          f"{realistic['frauds_caught']:,.0f} frauds caught, {realistic['false_alarms']:,.0f} false alarms, "
          f"precision {realistic['precision']:.1%}")
    for txn_type, stats in type_split.items():
        print(f"{txn_type} fraud: {stats['frauds']:,} ({stats['share_of_frauds']:.1%} of frauds), "
              f"{stats['fraud_value']:,.2f} units ({stats['share_of_fraud_value']:.1%} of fraud value)")
    print(f"accounts receiving a fraud TRANSFER that also send a fraud CASH_OUT: {linked_accounts}")
    print(f"wrote {out.relative_to(ROOT)} and figures/fraud_value_stopped.png")


if __name__ == "__main__":
    main()

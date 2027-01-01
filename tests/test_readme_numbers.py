"""The figures in the README, the technical notes and the model card must match the saved results."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def assert_says(page, phrases):
    text = (ROOT / page).read_text(encoding="utf-8")
    for phrase in phrases:
        assert phrase in text, f"{page} does not say: {phrase}"


@pytest.fixture
def results():
    return load("outputs/simple_rule_results.json")


@pytest.fixture
def methods(results):
    return results["later_hours"]["methods"]


def share_left_row(results, share_left):
    for row in results["thief_leaves_some"]:
        if row["share_left"] == share_left:
            return row


def test_readme(results, methods):
    model, checks, wider = methods["Trained model"], methods["Two checks"], methods["Wider check"]
    frauds = model["frauds_caught"] + model["frauds_missed"]
    one, ten = share_left_row(results, 0.01), share_left_row(results, 0.10)
    assert checks["honest_transactions_frozen"] == 0
    assert checks["frauds_caught_that_moved_money"] == model["frauds_caught_that_moved_money"]  # "a tie"
    assert one["Two checks"] == 0
    assert ten["Two checks"] == 0 and ten["Wider check"] == 0
    assert round(results["later_hours"]["honest_the_balance_covers"] / wider["honest_transactions_frozen"]) == 25
    assert_says("README.md", [
        f"caught {model['frauds_caught']:,} of {frauds:,} frauds and wrongly flagged {model['honest_transactions_frozen']} honest",
        f"They did just as well: **{checks['frauds_caught']:,} caught, with no false alarms**",
        f"The {checks['frauds_caught'] - model['frauds_caught']} extra were transfers of zero",
        f"the model caught {one['Trained model'] / one['frauds']:.0%}, or {one['Trained model, gaps rounded'] / one['frauds']:.0%} once",
        f"the model {one['Trained model'] / one['frauds']:.0%} and the wider check {one['Wider check'] / one['frauds']:.1%}",
        f"the model catches {ten['Trained model'] / ten['frauds']:.0%}",
        f"held up better, at {one['Model on before-transfer numbers'] / one['frauds']:.0%}, but still missed more than half",
        f"stopped {wider['honest_transactions_frozen']} honest transfers",
        f"it raised {methods['Model on before-transfer numbers']['honest_transactions_frozen']} false alarms",
        f"it wrongly flags {methods['Trained model, gaps rounded']['honest_transactions_frozen']}",
        f"on {results['later_hours']['transfers']:,} later transfers",
        f"{model['share_of_fraud_value_stopped']:.2%} against {checks['share_of_fraud_value_stopped']:.2%}",
    ])


def test_readme_training_hours():
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "| Training | Hours 1 to 392 |" in card
    assert "Hours 393 to 490, isotonic calibration. A missed fraud counts 100 times a false alarm" in card
    assert_says("README.md", ["learned from hours 1 to 392", "Hours 393 to 490 decided", "100 times worse than a false alarm"])


def test_notes_compare_methods(results, methods):
    phrases = []
    for name, row in methods.items():
        phrases.append(f"| {name} | {row['frauds_caught']:,} | {row['frauds_caught_that_moved_money']:,} | "
                       f"{row['honest_transactions_frozen']} | {row['share_of_fraud_value_stopped']:.2%} |")
    for row in results["thief_leaves_some"]:
        phrases.append(f"| {row['share_left'] * 100:g}% | {row['Two checks']:,} | {row['Trained model']:,} | "
                       f"{row['Trained model, gaps rounded']:,} | {row['Model on before-transfer numbers']:,} | {row['Wider check']:,} |")
    earlier, later = results["earlier_hours"], results["later_hours"]
    assert earlier["two_checks_false_alarms"] == 0
    phrases.append(f"catch {earlier['two_checks_caught']:,} of {earlier['frauds']:,} frauds")
    phrases.append(f"it stops {earlier['wider_check_false_alarms']:,} honest transfers")
    phrases.append(f"{later['honest_the_balance_covers']:,} of {later['honest']:,} in the later hours, and "
                   f"{earlier['honest_the_balance_covers']:,} of {earlier['honest']:,}")
    assert_says("docs/TECHNICAL_NOTES.md", phrases)


def test_notes_over_time(results):
    periods = pd.read_csv(ROOT / "dashboard" / "data" / "walk_forward_results.csv")
    phrases = []
    for i, checks in enumerate(results["two_checks_by_period"]):
        model = periods.iloc[i]
        phrases.append(f"| {checks['hours']} | {model['PR-AUC']:.4f} | {model['threshold']:.4f} | {model['Precision']:.1%} | "
                       f"{model['Recall']:.1%} | {checks['caught']:,} of {checks['frauds']:,} | {checks['false_alarms']} |")
    impact = load("dashboard/data/business_impact.json")
    phrases.append(f"about {impact['precision_at_real_fraud_rate']['precision']:.1%} of the model's flags")
    phrases.append(f"{impact['fraud_by_type']['CASH_OUT']['frauds']:,} of 2,754")
    drift = pd.read_csv(ROOT / "dashboard" / "data" / "psi_timeline.csv")
    last = drift[(drift["window_start_step"] == 701) & (drift["feature"] == "orig_drain_ratio")]
    phrases.append(f"the share of the balance sent reaches {last['psi'].iloc[0]:.2f}")
    assert_says("docs/TECHNICAL_NOTES.md", phrases)


def test_model_card():
    test = load("outputs/holdout_metrics.json")
    scenarios = load("dashboard/data/scenario_table.json")
    phrases = [
        f"XGBoost, {load('model/best_params.json')['n_estimators']} trees of depth {load('model/best_params.json')['max_depth']}",
        f"{test['frauds_caught']:,} of {test['holdout_frauds']:,} ({test['frauds_caught'] / test['holdout_frauds']:.1%})",
        f"| False alarms | {test['false_alarms']} |",
        f"| PR-AUC | {test['pr_auc']} |",
        f"cut-off of {test['operating_threshold']}",
        f"| Sends 99% of the balance | {scenarios['drain_sweep'][5]['fraud_probability']:.0%} |",
        f"| Sends all of it, and it arrives | {scenarios['drain_sweep'][6]['fraud_probability']:.1%} |",
        f"| Sends all of it, and none arrives | {scenarios['diversion_sweep'][0]['fraud_probability']:.1%} |",
        f"| Sends half, and none arrives | {scenarios['partial_skim']['fraud_probability']:.0%} |",
    ]
    for row in load("dashboard/data/feature_importance.json"):
        phrases.append(f"| {row['importance_pct']:.1f}% |")
    assert_says("MODEL_CARD.md", phrases)

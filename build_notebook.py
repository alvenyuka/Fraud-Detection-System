"""Write Fraud_Detection_System.ipynb. Edit this file, not the notebook, then run:

    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace Fraud_Detection_System.ipynb

The PaySim file must be in data/ first. The notebook takes about two minutes.
"""
import nbformat as nbf

NOTEBOOK = "Fraud_Detection_System.ipynb"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Do you need a model to catch mobile-money fraud?

A thief gets into someone's mobile-money account and sends the money out. I want to spot those transfers without stopping honest ones.

The data is [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), a public file of 6.36 million **simulated** transactions covering
about a month. I look for a pattern in the earlier hours, test it on the later ones, and then see whether a trained model does better.
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Look at the data
""")
code("""
import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from xgboost import XGBClassifier

sys.path.insert(0, "src")
import simple_rule
from features import FEATURE_COLS, engineer_features, pick_best_threshold, split_off_latest_steps
from train import load_xgb_params

logging.disable(logging.INFO)  # hide progress messages from the scripts
pd.options.display.float_format = "{:,.2f}".format

df = pd.read_csv("data/PS_20174392719_1491204439457_log.csv")
df.info(show_counts=True)
df.head()
""")
md("""
Each row is one transaction. `step` is the hour, `Orig` is the sender and `Dest` is the recipient. `isFraud` says whether it was fraud,
and `isFlaggedFraud` is the simulator's own warning.
""")
code("""
print("Missing values:", int(df.isna().sum().sum()))
print("Repeated rows:", int(df.duplicated().sum()))
print("Negative amounts or balances:", int((df.select_dtypes("float") < 0).any(axis=1).sum()))
print("Hours:", df["step"].min(), "to", df["step"].max(), "with", df["step"].nunique(), "different values")
print("Amount of exactly zero:", int((df["amount"] == 0).sum()), "rows, of which fraud:", int(df.loc[df["amount"] == 0, "isFraud"].sum()))

by_type = df.groupby("type").agg(transactions=("amount", "size"), median_amount=("amount", "median"), frauds=("isFraud", "sum"))
by_type
""")
md("""
Nothing is missing or repeated. Fraud only happens in transfers and cash-outs, and 16 frauds move an amount of zero, which is strange.
Next I check whether the balances make sense: money sent should leave one account and arrive in the other.
""")
code("""
moved = df["amount"] > 0
problems = pd.DataFrame({
    "sender shows 0 before and after": moved & (df["oldbalanceOrg"] == 0) & (df["newbalanceOrig"] == 0),
    "recipient shows 0 before and after": moved & (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0),
    "sent more than the sender had": df["amount"] > df["oldbalanceOrg"],
})
(problems.groupby(df["type"]).mean() * 100).round(1)
""")
md("""
The table shows percentages, and it looks bad. Most transfers send more than the sender had, and many accounts show zero before and after
money moved through them. Those zeros must mean "not recorded", not "empty".

## 2. Clean the data

| Problem | What I do |
|---|---|
| Three types of transaction never have fraud | Leave them out |
| Balances that were not recorded | Keep the rows and mark them. They are too common to drop |
| Sent more than the sender had | Keep and mark. Dropping them would remove most honest transfers and make fraud look common |
| 16 frauds with an amount of zero | Keep them, and say when they affect a result |
| Account names | Do not use them, because almost every sender appears once |
""")
code("""
transfers = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
transfers["sender_not_recorded"] = problems["sender shows 0 before and after"]
transfers["sent_more_than_had"] = problems["sent more than the sender had"]

print(f"Rows kept: {len(transfers):,} of {len(df):,}")
print(f"Frauds kept: {transfers['isFraud'].sum():,} of {df['isFraud'].sum():,}")
print(f"Senders who appear once: {(~transfers['nameOrig'].duplicated(keep=False)).mean():.1%}")
del df, problems
""")
md("""
## 3. Set the later hours aside

A fraud team only knows the past. So I look for patterns in hours 1 to 490, and keep hours 491 to 743 for the test.
""")
code("""
earlier = transfers[transfers["step"] <= 490]
later = transfers[transfers["step"] > 490]
for name, part in [("Hours 1 to 490", earlier), ("Hours 491 to 743", later)]:
    print(f"{name}: {len(part):,} transfers, {part['isFraud'].sum():,} frauds ({part['isFraud'].mean():.2%})")

print("\\nMarked rows in the earlier hours, % of each group (0 = honest, 1 = fraud):")
print((earlier.groupby("isFraud")[["sender_not_recorded", "sent_more_than_had"]].mean() * 100).round(1).to_string())
""")
md("""
Fraud is ten times more common in the later hours. Honest activity drops late in the simulation, while the fraud carries on.

The marks already say something. Nine in ten honest transfers send more than the sender had, but almost no fraud does.

## 4. What does a fraud look like?
""")
code("""
fraud = earlier[earlier["isFraud"] == 1]
honest = earlier[earlier["isFraud"] == 0]

print("Sent the whole balance, to the last unit:")
print(f"  fraud  {(fraud['amount'] == fraud['oldbalanceOrg']).mean():.1%}")
print(f"  honest {(honest['amount'] == honest['oldbalanceOrg']).sum()} of {len(honest):,}")

rest = fraud[fraud["amount"] != fraud["oldbalanceOrg"]]
print(f"  honest transfers the balance covers: {simple_rule.balance_covers_it(honest).sum():,}")
print(f"\\nThe other {len(rest)} frauds, most common amounts:")
print(rest["amount"].value_counts().head(3).to_string())
rest[["type", "amount", "oldbalanceOrg", "newbalanceOrig"]].head(4)
""")
md("""
This is the main finding. **Nearly every thief sends exactly the whole balance, and no honest transfer does.** It is partly a quirk of the
simulator: only about 259,000 honest transfers are covered by the balance at all. A real system would refuse the rest.

Most of the other frauds are for exactly 10,000,000. No fraud in these hours is larger, so a thief who finds a bigger account seems to
stop there. Honest customers send that amount too, so the second check also needs to look at the balance.

1. Does the transfer send exactly the whole balance?
2. Does it send exactly 10,000,000, from an account that holds at least that much?
""")
code("""
caught = simple_rule.two_checks(fraud).sum()
false_alarms = simple_rule.two_checks(honest).sum()
print("Honest transfers of exactly 10,000,000:", (honest["amount"] == 10_000_000).sum())
print(f"Earlier hours: {caught:,} of {len(fraud):,} frauds caught, {false_alarms} false alarms")
""")

# ---------------------------------------------------------------- 5
md("""
## 5. Do the checks work on later hours?
""")
code("""
later_fraud = later["isFraud"] == 1
flags = simple_rule.two_checks(later)
print(f"Two checks: {(flags & later_fraud).sum():,} of {later_fraud.sum():,} frauds caught, {(flags & ~later_fraud).sum()} false alarms")
print("Of those caught, frauds with an amount of zero:", (flags & later_fraud & (later["amount"] == 0)).sum())
later.loc[later_fraud & ~flags, ["type", "amount", "oldbalanceOrg", "newbalanceOrig"]]
""")
md("""
They catch all but 2, without stopping a single honest transfer. Both misses came from accounts holding more than 10,000,000, where the
thief took the part above that. The zero-amount frauds count as caught because zero was their whole
balance. I would not read much into those 10.

## 6. Does a model do better?

I train XGBoost, which combines many small decision trees. It gets five numbers: the amount, how far each side's balance is from what
it should be, the share of the balance sent, and the amount compared with what the recipient had.

The settings were chosen on hours 1 to 350 (`src/tune.py`). The model learns from hours 1 to 392. Hours 393 to 490 turn its scores into
probabilities and set the cut-off, counting a missed fraud as 100 times worse than a false alarm. That number is my assumption.
""")
code("""
learn, adjust = split_off_latest_steps(engineer_features(earlier))
trees = XGBClassifier(**load_xgb_params())
trees.fit(learn[FEATURE_COLS], learn["isFraud"])
model = CalibratedClassifierCV(FrozenEstimator(trees), method="isotonic")
model.fit(adjust[FEATURE_COLS], adjust["isFraud"])
cut_off = pick_best_threshold(adjust["isFraud"].to_numpy(), model.predict_proba(adjust[FEATURE_COLS])[:, 1])
trained = {"model": model, "operating_threshold": cut_off}

# The same again, using only what is known before the transfer
before_model = simple_rule.train_model(earlier, simple_rule.BEFORE_COLS)

outcomes = pd.DataFrame(simple_rule.compare(later, trained, before_model)).T
table = outcomes[["frauds_caught", "frauds_caught_that_moved_money", "honest_transactions_frozen"]].astype(int)
table["fraud value caught, %"] = outcomes["share_of_fraud_value_stopped"] * 100
table.columns = ["Frauds caught", "Of those, moved money", "False alarms", "Fraud value caught, %"]
table.drop(index=["Wider check", "Trained model, gaps rounded"])
""")
md("""
**It is a tie.** On frauds that moved money, both catch 2,742 of 2,744. The model wrongly flags 3 honest transfers and the checks none. The
model catches slightly more of the money, because the checks miss one large fraud.

The checks have one real advantage: they only need the amount and the balance before the transfer, so they could stop it. Two of the
model's five numbers need the balances afterwards. A model that sees only the "before" numbers catches one more fraud, but wrongly
flags 393 honest transfers.
""")
code("""
model_says = simple_rule.model_flags(later, trained)
columns = ["type", "amount", "oldbalanceOrg", "isFraud"]
print("Honest transfers the model flagged:")
wrong = later.loc[model_says & ~later_fraud, columns].copy()
wrong["share of balance sent, %"] = 100 * wrong["amount"] / wrong["oldbalanceOrg"]
wrong
""")
md("""
All three sent more than 99% of their balance, so the model has learned much the same habit as my first check. But many other honest
people also sent more than 99%. Why were they not flagged?

""")
code("""
near_all = later[~later_fraud & simple_rule.wider_check(later, 0.992)]
gap = near_all["oldbalanceOrg"] - near_all["amount"] - near_all["newbalanceOrig"]
print("Honest transfers of 99.2% to 100% of the balance:", len(near_all))
print("Gap between the sender's balance and what it should be:")
print("  exactly 0:", (gap == 0).sum())
print("  not 0, but far below a cent:", ((gap != 0) & (gap.abs() < 0.0001)).sum())
print("  a cent or more:", (gap.abs() >= 0.0099).sum())
print("A few of the tiny ones:", gap[(gap != 0) & (gap.abs() < 0.0001)].head(3).tolist())

rounded = simple_rule.model_flags(later, trained, round_to_cents=True)
print("\\nHonest transfers flagged, as trained:", (model_says & ~later_fraud).sum())
print("Honest transfers flagged, gaps rounded to the cent:", (rounded & ~later_fraud).sum())
""")
md("""
This is a fault in my model. Nearly all of these gaps should be 0, but the computer stores many as tiny numbers far below a cent. The model
reads some of those as a sign of an honest transfer. So the 3 false alarms are partly luck, and 94 is the fairer number.

## 7. What if the thief changes that habit?

Real thieves adapt. I take the later frauds and change one thing: the thief leaves a little money behind.
""")
code("""
rows = simple_rule.thieves_who_leave_some(later, trained, before_model)
habit = pd.DataFrame(rows).set_index("share_left")
frauds = habit.pop("frauds").iloc[0]
habit.index = (habit.index * 100).map("{:.1f}%".format)
habit.index.name = "Left behind"
print(f"Frauds caught, out of {frauds:,} (the zero amounts are left out)")
habit
""")
code("""
ax = (100 * habit.loc[["0.0%", "1.0%", "10.0%"], ["Two checks", "Trained model", "Wider check"]].T / frauds).plot.bar(figsize=(8, 3.6), color=["#9dbdd3", "#b3541e", "#5e2a0e"], rot=0, width=0.75)
ax.set_ylabel("Frauds caught, %")
ax.set_title("Leaving money behind defeats every method sooner or later", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(["Takes everything", "Leaves 1% behind", "Leaves 10% behind"], frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
""")
md("""
**A thief who leaves 1% behind gets past both checks every time, and past the model 19 times in 20.** Part of that is the rounding
fault: with the gaps rounded, the model catches 446. The model on "before" numbers does better, but still loses more than half. The near-perfect scores in section 6 depend mostly on one habit of the simulated thieves.

## 8. A wider check, and what it costs

The last column is a third check: flag a transfer the balance covers, if it sends 95% or more of the balance (or of 10,000,000, if that is
smaller). It survives the 1% trick, but it only moves the line. A thief who leaves 6% gets past it. And some honest people also send
almost everything, so I count them in the earlier hours.
""")
code("""
covered = simple_rule.balance_covers_it(honest).sum()
for share in [1.0, 0.99, 0.95, 0.90, 0.80]:
    stopped = simple_rule.wider_check(honest, share).sum()
    print(f"Flag {share:.0%} or more: {stopped:,} honest transfers stopped, {stopped / covered:.1%} of those the balance covers")

honest_later = later[~later_fraud]
stopped = simple_rule.wider_check(honest_later).sum()
covered = simple_rule.balance_covers_it(honest_later).sum()
print(f"\\nLater hours at 95%: {stopped:,} of {covered:,} ({stopped / covered:.1%})")
""")
md("""
The more a thief has to leave behind, the more honest people get stopped. 95% is only a round number I picked to show this. Where to draw
the line is a business decision.

## 9. What I conclude

- On this data, two checks do as well as a trained model. They are easier to explain and could act before the money leaves.
- A score near 100% was a warning, not a success. It came mostly from one habit in the simulator.
- A fixed rule, or a model trained on one kind of theft, is easy to get around. I would ask for real data with customer history before
  building a bigger model, and use the simple checks as the score to beat.

What to keep in mind:

- Leaving money behind is my own change to simulated data, not something thieves were seen doing.
- I had seen the whole file in earlier versions of this project. The checks come from the earlier hours, but I was not blind to the later ones.
- No honest transfer in the simulator is for exactly the balance. In real life some are, so the first check would raise false alarms there.
""")
code("""
saved = json.loads(Path("outputs/simple_rule_results.json").read_text())
assert saved["later_hours"]["methods"] == simple_rule.compare(later, joblib.load("model/xgb_fraud_model.pkl"), before_model)
for name in saved["later_hours"]["methods"]:
    for column in ["frauds_caught", "honest_transactions_frozen"]:
        assert saved["later_hours"]["methods"][name][column] == outcomes.loc[name, column]
print("The notebook, the saved results and the model behind the demo agree")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for i, cell in enumerate(nb["cells"]):
    cell["id"] = f"cell-{i:02d}"
nbf.write(nb, NOTEBOOK)
print(f"wrote {NOTEBOOK} with {len(cells)} cells")

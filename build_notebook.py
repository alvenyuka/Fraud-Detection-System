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
print("\\nMarked rows, % of each group (0 = honest, 1 = fraud):")
print((transfers.groupby("isFraud")[["sender_not_recorded", "sent_more_than_had"]].mean() * 100).round(1).to_string())
del df, problems
""")
md("""
The marks already say something. Nine in ten honest transfers send more than the sender had, but almost no fraud does.

## 3. Set the later hours aside

A fraud team only knows the past. So I look for patterns in hours 1 to 490, and keep hours 491 to 743 for the test.
""")
code("""
earlier = transfers[transfers["step"] <= 490]
later = transfers[transfers["step"] > 490]
for name, part in [("Hours 1 to 490", earlier), ("Hours 491 to 743", later)]:
    print(f"{name}: {len(part):,} transfers, {part['isFraud'].sum():,} frauds ({part['isFraud'].mean():.2%})")
""")
md("""
Fraud is ten times more common in the later hours. Honest activity drops late in the simulation, while the fraud carries on.

## 4. What does a fraud look like?
""")
code("""
fraud = earlier[earlier["isFraud"] == 1]
honest = earlier[earlier["isFraud"] == 0]

print("Sent the whole balance, to the last unit:")
print(f"  fraud  {(fraud['amount'] == fraud['oldbalanceOrg']).mean():.1%}")
print(f"  honest {(honest['amount'] == honest['oldbalanceOrg']).sum()} of {len(honest):,}")

rest = fraud[fraud["amount"] != fraud["oldbalanceOrg"]]
print(f"\\nThe other {len(rest)} frauds, most common amounts:")
print(rest["amount"].value_counts().head(3).to_string())
rest[["type", "amount", "oldbalanceOrg", "newbalanceOrig"]].head(4)
""")
md("""
This is the main finding. **Nearly every thief takes the whole balance, and not one honest customer does.**

Most of the others sent exactly 10,000,000. That looks like the most the simulator lets anyone send at once, so a thief who finds a
bigger account takes the maximum. I can turn both habits into checks:

1. Does the transfer send the whole balance?
2. Does it send exactly 10,000,000, from an account that holds at least that much?
""")
code("""
caught = simple_rule.two_checks(fraud).sum()
false_alarms = simple_rule.two_checks(honest).sum()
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
outcomes = pd.DataFrame(simple_rule.compare(later, trained)).T
table = outcomes[["frauds_caught", "frauds_missed", "honest_transactions_frozen"]].astype(int)
table["fraud value caught, %"] = outcomes["share_of_fraud_value_stopped"] * 100
table.columns = ["Frauds caught", "Frauds missed", "False alarms", "Fraud value caught, %"]
table.drop(index="Wider check")
""")
md("""
The model does not beat the checks. It catches 10 fewer frauds and stops 3 honest transfers. It does catch slightly more of the money,
because the checks miss one large fraud.

The checks have a bigger advantage. **They only need the amount and the balance before the transfer, so they could stop it.** Two of the
model's five numbers need the balances afterwards, when the money has already moved.
""")
code("""
model_says = simple_rule.model_flags(later, trained)
columns = ["type", "amount", "oldbalanceOrg", "isFraud"]
print("Honest transfers the model stopped:")
wrong = later.loc[model_says & ~later_fraud, columns].copy()
wrong["share of balance sent, %"] = 100 * wrong["amount"] / wrong["oldbalanceOrg"]
wrong
""")
md("""
All three sent more than 99% of their balance. So the model has learned much the same habit as my first check.

## 7. What if the thief changes that habit?

Real thieves adapt. I take the later frauds and change one thing: the thief leaves a little money behind.
""")
code("""
rows = simple_rule.thieves_who_leave_some(later, trained)
habit = pd.DataFrame(rows).set_index("share_left")
frauds = habit.pop("frauds").iloc[0]
habit.index = [f"{share:.1%}" for share in habit.index]
habit.index.name = "Left behind"
print(f"Frauds caught, out of {frauds:,} (the zero amounts are left out)")
habit
""")
code("""
ax = (100 * habit.loc[["0.0%", "1.0%"]].T / frauds).plot.bar(figsize=(8, 3.6), color=["#9dbdd3", "#b3541e"], rot=0, width=0.75)
ax.set_ylabel("Frauds caught, %")
ax.set_title("Leaving 1% behind defeats the model and the two checks", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(["Takes everything", "Leaves 1% behind"], frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
""")
md("""
**A thief who leaves 1% behind gets past both checks every time, and past the model five times in six.** The near-perfect scores in
section 6 depend on one habit of the simulated thieves.

## 8. A wider check, and what it costs

The last column is a third check: flag anyone sending 95% or more of what they could send. It survives the 1% trick. But some honest
people also send almost everything.
""")
code("""
honest_later = later[~later_fraud]
for share in [1.0, 0.99, 0.95, 0.90, 0.80]:
    stopped = simple_rule.wider_check(honest_later, share).sum()
    print(f"Flag {share:.0%} or more of the balance: {stopped:,} honest transfers stopped ({stopped / len(honest_later):.2%})")
""")
md("""
At 95%, that is 577 honest transfers in about ten and a half days, or 4 to 5 in every 1,000. Whether that is worth it is a business
decision. A step like "confirm with your PIN again" would cost those customers much less than a freeze.

## 9. What I conclude

- On this data, two checks do the job of a trained model. They are easier to explain and can act before the money leaves.
- A score near 100% was a warning, not a success. It came from one habit in the simulator.
- I would not use any of these numbers to promise a result at a real company. I would start with the wider check, ask for a second
  confirmation instead of a freeze, and train a model once there is real data with customer history.

What to keep in mind:

- The 1% test is my own change to simulated data, not something thieves were seen doing.
- I had seen the whole file in earlier versions of this project. The checks come from the earlier hours, but I was not blind to the later ones.
- The simulator has no honest customer who empties an account. Real life does, so the first check would raise false alarms there.
""")
code("""
saved = json.loads(Path("outputs/simple_rule_results.json").read_text())
assert saved["later_hours"]["methods"] == simple_rule.compare(later, joblib.load("model/xgb_fraud_model.pkl"))
for name in saved["later_hours"]["methods"]:
    assert saved["later_hours"]["methods"][name]["frauds_caught"] == outcomes.loc[name, "frauds_caught"]
print("The notebook, the saved results and the model behind the demo agree")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for i, cell in enumerate(nb["cells"]):
    cell["id"] = f"cell-{i:02d}"
nbf.write(nb, NOTEBOOK)
print(f"wrote {NOTEBOOK} with {len(cells)} cells")

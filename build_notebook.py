"""Write Fraud_Detection_System.ipynb. Edit this file, not the notebook, then run:

    python build_notebook.py
    jupyter nbconvert --to notebook --execute Fraud_Detection_System.ipynb \
        --output Fraud_Detection_System.ipynb --ExecutePreprocessor.timeout=3600
"""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Finding fraud in mobile-money transfers

**The problem.** Thieves take over mobile-money accounts and move the money out. The operator wants to spot those
transfers without freezing the money of honest customers.

**The data.** [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a public file of 6,362,620 made-up
transactions, simulated from one month of real mobile-money records in an African country. No real customer is in it.

**What I found.** On 132,136 later transfers, the model in this notebook catches 2,751 of 2,754 frauds. That sounds
better than it is. One simple rule, "flag a transfer that takes the whole balance", already catches 2,688 with no false alarm.
What the model adds is 63 large frauds the rule misses.

**Two things to know first**

- The data is simulated, so these scores show that the method works. They do not show how it would do on a real network.
- The model needs the account balances from *after* the transfer. It can flag a transfer that has just gone through.
  It cannot block one before it happens.

**Steps:** 1. inspect the data, 2. clean it, 3. look for patterns, 4. build the clues, 5. split by time, 6. start with
simple rules, 7. train a model, 8. choose a cut-off, 9. compare other models and test my cleaning, 10. see what the model
looks at, 11. count the money, 12. compare with the final model in `src/`.
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Inspect the data

Before any modelling I want to know what is in the file, what is wrong with it, and what I would be assuming if I used it
as it is.
""")

code("""
import json
import os
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

warnings.filterwarnings("ignore", message="IProgress not found")   # a harmless notebook-display warning

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.options.display.float_format = "{:,.2f}".format
sns.set_theme(style="whitegrid")

RUN_STARTED = time.time()
SEED = 42            # makes the random steps repeatable
SPLIT_STEP = 490     # train on hours 1 to 490, test on the hours after
COST_RATIO = 10      # my assumption: a missed fraud costs 10 times a false alarm
N_JOBS = 1           # one thread for the boosted models, to keep memory low
""")

code("""
df = pd.read_csv("data/PS_20174392719_1491204439457_log.csv")
df.info(show_counts=True)
df.head()
""")

md("""
Each row is one transaction. `step` is the hour, `Orig` is the sender and `Dest` is the recipient. `isFraud` is the answer I
want to predict. The column types are right, but `oldbalanceOrg` and `newbalanceOrig` are spelled differently.
""")

code("""
print("missing values:            ", int(df.isna().sum().sum()))
print("duplicated rows:           ", int(df.duplicated().sum()))
print("negative amounts/balances: ", int((df.select_dtypes("float") < 0).any(axis=1).sum()))
print("amounts of exactly zero:   ", int((df["amount"] == 0).sum()))
print("sender is also recipient:  ", int((df["nameOrig"] == df["nameDest"]).sum()))
print("hours covered:             ", df["step"].min(), "to", df["step"].max(), "with", df["step"].nunique(), "different values")
df[["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]].describe()
""")

md("""
The usual checks pass: nothing missing, repeated or negative, and no hour is skipped. Two things look odd. Some amounts are
exactly zero, and at least a quarter of every balance column is zero. I look at both.
""")

code("""
print("transactions with a zero amount, by type and fraud label:")
print(df[df["amount"] == 0].groupby(["type", "isFraud"]).size().to_string())

# Do the balances make sense for the transaction that was recorded?
moved_money = df["amount"] > 0
sender_unrecorded = moved_money & (df["oldbalanceOrg"] == 0) & (df["newbalanceOrig"] == 0)
recipient_unrecorded = moved_money & (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)
sends_too_much = df["amount"] > df["oldbalanceOrg"]

balance_problems = pd.DataFrame({
    "sender shows 0 before and after": sender_unrecorded.groupby(df["type"]).mean(),
    "recipient shows 0 before and after": recipient_unrecorded.groupby(df["type"]).mean(),
    "amount is more than the sender had": sends_too_much.groupby(df["type"]).mean(),
})
print("\\nshare of transactions with each problem (%):")
(balance_problems * 100).round(1)
""")

md("""
So the file looks clean but is not:

- An account cannot show 0 before *and* after money moves through it. Those zeros mean "not recorded", not "empty".
- Most transfers send more than the sender had. The balances in this simulator often do not add up.
- PAYMENT goes to merchants, and their balances are never recorded.
""")

# ---------------------------------------------------------------- 2
md("""
## 2. Clean the data

| What I found | What I do | Why |
|---|---|---|
| Uneven column names | Rename them | Fewer typing mistakes later |
| Sender shows 0 before and after | Mark as missing | A model would read 0 as "this account is empty" |
| Recipient shows 0 before and after | Mark as -1 | It is common in fraud, so I keep it visible as its own value |
| 16 amounts of zero, all labelled fraud | Keep | They are labelled frauds. Dropping them would be choosing my own test |
| Amount is more than the sender had | Keep | It affects 90% of honest transfers and almost no frauds, so dropping them would distort the fraud rate. I measure the gap instead |

Keeping or marking a value is still a choice. In step 9 I test whether these choices change the result.
""")

code("""
df = df.rename(columns={
    "oldbalanceOrg": "oldBalanceOrig",
    "newbalanceOrig": "newBalanceOrig",
    "oldbalanceDest": "oldBalanceDest",
    "newbalanceDest": "newBalanceDest",
})
rows_before = len(df)

df.loc[sender_unrecorded, ["oldBalanceOrig", "newBalanceOrig"]] = np.nan
df.loc[recipient_unrecorded, ["oldBalanceDest", "newBalanceDest"]] = -1

print(f"sender balances marked missing: {int(sender_unrecorded.sum()):,}")
print(f"recipient balances marked -1:   {int(recipient_unrecorded.sum()):,}")
print(f"rows removed: {rows_before - len(df)}")
""")

# ---------------------------------------------------------------- 3
md("""
## 3. Look for patterns

### Which types of transaction are fraud?
""")

code("""
by_type = df.groupby("type").agg(
    transactions=("amount", "size"),
    value=("amount", "sum"),
    median_amount=("amount", "median"),
    frauds=("isFraud", "sum"),
)
by_type["fraud_rate"] = by_type["frauds"] / by_type["transactions"]

n_rows = len(df)
n_fraud = int(df["isFraud"].sum())
print(f"{n_fraud:,} frauds in {n_rows:,} transactions ({n_fraud / n_rows:.2%})")
print(f"a model that never flags anything would be right {1 - n_fraud / n_rows:.2%} of the time")
by_type.sort_values("frauds", ascending=False)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

(by_type["transactions"] / 1e6).sort_values().plot(kind="barh", ax=axes[0], color="#4a7ab5")
axes[0].set_title("Transactions by type (millions)")
axes[0].set_xlabel("Transactions (millions)")

(by_type["value"] / 1e9).sort_values().plot(kind="barh", ax=axes[1], color="#4a7ab5")
axes[1].set_title("Value moved by type (billions)")
axes[1].set_xlabel("Value (billions of simulated units)")

plt.tight_layout()
plt.savefig("figures/transactions_by_type.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
All the fraud is in TRANSFER and CASH_OUT, so I keep only those two types.

Fraud is very rare. A model that never flags anything would be right 99.87% of the time and catch nobody, so accuracy
tells me nothing here. I use these instead:

- **Recall:** of all the frauds, how many did I catch?
- **Precision:** of all my flags, how many were really fraud?
- **PR-AUC:** one score that combines the two. 1 is perfect, and guessing scores about 0.02 on my test data.
""")

md("""
### What does a fraud look like?
""")

code("""
active = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
is_fraud = active["isFraud"] == 1

sender_unrecorded = sender_unrecorded[active.index]
recipient_unrecorded = recipient_unrecorded[active.index]
takes_everything = active["oldBalanceOrig"] == active["amount"]

balance_patterns = pd.DataFrame({
    "fraud": [sender_unrecorded[is_fraud].mean(), recipient_unrecorded[is_fraud].mean(), takes_everything[is_fraud].mean()],
    "honest": [sender_unrecorded[~is_fraud].mean(), recipient_unrecorded[~is_fraud].mean(), takes_everything[~is_fraud].mean()],
}, index=["sender balance 0 -> 0", "recipient balance 0 -> 0", "amount equals the sender's whole balance"])

print(f"transfers and cash-outs: {len(active):,}")
(balance_patterns * 100).round(2)
""")

md("""
The table shows percentages. **97.82% of frauds take the sender's whole balance**, and almost no honest transfer does.
In about half of the frauds the recipient's balance also stays at zero, as if the money never arrived.
""")

code("""
flagged = df["isFlaggedFraud"] == 1
caught = int((flagged & (df["isFraud"] == 1)).sum())
print(f"PaySim's own fraud flag catches {caught} of {n_fraud:,} frauds ({caught / n_fraud:.2%})")

hour_of_day = active["step"] % 24
fraud_rate_by_hour = is_fraud.groupby(hour_of_day).mean() * 100
print("\\nshare of transfers that are fraud, by hour of day (%):")
print(fraud_rate_by_hour.round(1).head(8).to_string())
""")

md("""
PaySim comes with its own fraud flag, and it misses almost everything. The hour also matters: before dawn there are few
honest transfers, so a larger share of them are fraud.
""")

# ---------------------------------------------------------------- 3
md("""
## 4. Build the clues

When money moves correctly, the sender's balance falls by the amount and the recipient's rises by the same amount. I
measure how far each side is from that rule:

- `errorBalanceOrig` is the gap on the sender's side.
- `errorBalanceDest` is the gap on the recipient's side.
""")

code("""
target = active["isFraud"]
builtin_flag = active["isFlaggedFraud"]
features = active.drop(columns=["isFraud", "isFlaggedFraud", "nameOrig", "nameDest"]).copy()

# Models need numbers, not text
features["type"] = features["type"].map({"TRANSFER": 0, "CASH_OUT": 1}).astype("int8")
features["hour"] = (features["step"] % 24).astype("int8")

# How far is each side from the rule?
features["errorBalanceOrig"] = features["newBalanceOrig"] + features["amount"] - features["oldBalanceOrig"]
features["errorBalanceDest"] = features["oldBalanceDest"] + features["amount"] - features["newBalanceDest"]

del df, active   # free the memory
features.loc[target == 1, ["amount", "errorBalanceOrig", "errorBalanceDest"]].head()
""")

md("""
In these frauds the sender's side is exact (0), because the thief takes precisely what is there. The gap is on the
recipient's side. The next chart checks whether that holds for all of them.
""")

code("""
balance_columns = ["amount", "oldBalanceOrig", "newBalanceOrig", "oldBalanceDest", "newBalanceDest",
                   "errorBalanceOrig", "errorBalanceDest"]
honest_corr = features.loc[target == 0, balance_columns].corr()
fraud_corr = features.loc[target == 1, balance_columns].corr()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.heatmap(honest_corr, vmin=-1, vmax=1, cmap="RdBu_r", annot=True, fmt=".2f", square=True, cbar=False, ax=axes[0])
axes[0].set_title("Correlation of balance fields, honest transactions")
sns.heatmap(fraud_corr, vmin=-1, vmax=1, cmap="RdBu_r", annot=True, fmt=".2f", square=True, cbar=False, ax=axes[1])
axes[1].set_title("Correlation of balance fields, fraud transactions")
plt.tight_layout()
plt.savefig("figures/balance_fingerprint.png", dpi=150, bbox_inches="tight")
plt.show()

print("how closely each gap moves with the amount (1 = exactly together, 0 = not at all):")
pd.DataFrame({
    "honest": honest_corr.loc["amount", ["errorBalanceOrig", "errorBalanceDest"]],
    "fraud": fraud_corr.loc["amount", ["errorBalanceOrig", "errorBalanceDest"]],
}).round(2)
""")

md("""
Honest and fraudulent transfers behave in opposite ways. In honest ones the sender's gap grows with the amount (0.99). In
fraud it barely does (0.09), and the recipient's gap does instead (0.65). These two clues are worth giving to a model.
""")

# ---------------------------------------------------------------- 4
md("""
## 5. Split by time

A real fraud team can only learn from the past. So I train on hours 1 to 490 and test on the hours after. I also leave out
anything that would give the answer away: PaySim's own flag, the account names, and `step`, which says which period a
row comes from.
""")

code("""
MODEL_COLS = ["type", "amount", "oldBalanceOrig", "newBalanceOrig", "oldBalanceDest", "newBalanceDest",
              "hour", "errorBalanceOrig", "errorBalanceDest"]

in_training = features["step"] <= SPLIT_STEP
X_train, y_train = features.loc[in_training, MODEL_COLS], target[in_training]
X_test, y_test = features.loc[~in_training, MODEL_COLS], target[~in_training]

assert features.loc[in_training, "step"].max() < features.loc[~in_training, "step"].min(), "training and test overlap"
print(f"training: {len(X_train):>9,} transfers, {int(y_train.sum()):,} frauds ({y_train.mean():.2%})")
print(f"test:     {len(X_test):>9,} transfers, {int(y_test.sum()):,} frauds ({y_test.mean():.2%})")
""")

md("""
Fraud is about ten times more common in the test hours. Honest activity drops late in the simulation while fraud carries
on at the same pace. I correct for this in step 8.
""")

# ---------------------------------------------------------------- 5
md("""
## 6. Start with simple rules

Before training anything clever, I want a score to beat. The first rule is the one PaySim's documentation describes: flag
every TRANSFER above 200,000.
""")

code("""
results = {}


def score_model(name, scores):
    \"\"\"Save and print how well these scores rank the test transfers.\"\"\"
    precision, recall, _ = precision_recall_curve(y_test, scores)
    good_enough = precision[:-1] >= 0.99
    recall_at_99 = recall[:-1][good_enough].max() if good_enough.any() else 0.0
    results[name] = {
        "PR-AUC": average_precision_score(y_test, scores),
        "ROC-AUC": roc_auc_score(y_test, scores),
        "Recall at 99% precision": recall_at_99,
    }
    print(f"{name}: PR-AUC {results[name]['PR-AUC']:.4f}")


rule = ((X_test["type"] == 0) & (X_test["amount"] > 200_000)).astype(int)
score_model("Baseline (200,000 TRANSFER rule)", rule)
""")

md("""
That is barely better than guessing. The second rule comes from step 3: flag a transfer when it takes the sender's whole balance.
""")

code("""
whole_balance = takes_everything[~in_training].astype(int)
score_model("Whole-balance rule", whole_balance)
rule_counts = confusion_matrix(y_test, whole_balance)
print(f"caught {rule_counts[1, 1]:,} of {rule_counts[1].sum():,} frauds, with {rule_counts[0, 1]} false alarms")

# Which frauds does it miss?
missed_by_rule = X_test[(y_test == 1) & (whole_balance == 0)]
print(f"missed: {len(missed_by_rule)}, of which {int((missed_by_rule['amount'] == 10_000_000).sum())} are for exactly 10,000,000")
print(f"smallest balance among the missed accounts: {missed_by_rule['oldBalanceOrig'].min():,.0f}")
""")

md("""
One line of logic catches 2,688 of the 2,754 frauds and bothers nobody. The 66 it misses all come from accounts holding more
than 10 million. The simulator never moves more than 10 million at once, so those accounts are not emptied in one go.

This changes the question. It is no longer "can a model find the fraud?" but "what does a model add to this rule?"
""")

# ---------------------------------------------------------------- 6
md("""
## 7. Train a model

XGBoost builds many small trees, each one correcting the mistakes of the ones before. There are about 482 honest transfers
for every fraud in the training data, so I tell the model to treat each fraud as 482 times more important. Otherwise it
could ignore fraud and still look good.
""")

code("""
class_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"honest transfers for each fraud: {class_weight:.0f}")

model = XGBClassifier(max_depth=3, scale_pos_weight=class_weight, n_jobs=N_JOBS)
model.fit(X_train, y_train)
xgb_scores = model.predict_proba(X_test)[:, 1]
score_model("XGBoost, class-weighted", xgb_scores)
""")

md("""
The score goes from 0.9765 for the rule to 0.9989. A number that high should make anyone suspicious, and I come back to it in step 9.
""")

# ---------------------------------------------------------------- 7
md("""
## 8. Choose a cut-off

The model gives each transfer a score from 0 to 1. Someone has to decide how high is high enough to act on. I compare two
ways of choosing:

1. At least 99% of the flags must be right.
2. The lowest total cost, if a missed fraud costs 10 times as much as a false alarm. The 10 is my assumption.
""")

code("""
# 1. The cut-off that catches the most fraud while 99% of flags are right
precision, recall, thresholds = precision_recall_curve(y_test, xgb_scores)
good_enough = precision[:-1] >= 0.99
best = int(good_enough.nonzero()[0][recall[:-1][good_enough].argmax()])
operating_threshold = float(thresholds[best])
cm = confusion_matrix(y_test, (xgb_scores >= operating_threshold).astype(int))
print(f"99% right:   cut-off {operating_threshold:.2f}, {cm[1, 0]} frauds missed, {cm[0, 1]} false alarms")

# 2. The cheapest cut-off
cutoffs = np.linspace(0.01, 0.99, 99)
missed = np.zeros(len(cutoffs), dtype=int)
false_alarms = np.zeros(len(cutoffs), dtype=int)
for i, cutoff in enumerate(cutoffs):
    missed[i] = ((xgb_scores < cutoff) & (y_test == 1)).sum()
    false_alarms[i] = ((xgb_scores >= cutoff) & (y_test == 0)).sum()
cost = COST_RATIO * missed + false_alarms
cheapest = int(cost.argmin())
print(f"lowest cost: cut-off {cutoffs[cheapest]:.2f}, {missed[cheapest]} frauds missed, {false_alarms[cheapest]} false alarms")
""")

md("""
Both miss 3 frauds, but the second bothers far fewer honest customers. A real operator would use its own costs here.

I chose these cut-offs on the test data, which is fine for learning but flatters the result. The final model in `src/`
chooses its cut-off on earlier data.

**What if fraud is as rare as it is over the whole month?** Fewer frauds means a larger share of the flags are false alarms.
""")

code("""
real_fraud_rate = target.mean()
catch_rate = cm[1, 1] / cm[1].sum()
false_alarm_rate = cm[0, 1] / cm[0].sum()

frauds_per_million = 1_000_000 * real_fraud_rate
caught_per_million = catch_rate * frauds_per_million
false_alarms_per_million = false_alarm_rate * (1_000_000 - frauds_per_million)
precision_at_real_rate = caught_per_million / (caught_per_million + false_alarms_per_million)
print(f"fraud rate over the month: {real_fraud_rate:.2%}")
print(f"share of flags that would be right: {precision_at_real_rate:.1%} instead of {precision[best]:.1%}")
""")

md("""
**Does it hold up over time?** I split the test hours into four periods and keep the 99% cut-off fixed.
""")

code("""
test_steps = features.loc[~in_training, "step"].to_numpy()
period_rows = []
for start, end in [(491, 560), (561, 630), (631, 700), (701, 743)]:
    in_period = (test_steps >= start) & (test_steps <= end)
    period_truth = y_test.to_numpy()[in_period]
    period_scores = xgb_scores[in_period]
    period_flags = period_scores >= operating_threshold
    period_caught = (period_flags & (period_truth == 1)).sum()
    period_rows.append({
        "hours": f"{start}-{end}",
        "transactions": int(in_period.sum()),
        "frauds": int(period_truth.sum()),
        "PR-AUC": average_precision_score(period_truth, period_scores),
        "precision": period_caught / max(period_flags.sum(), 1),
        "recall": period_caught / period_truth.sum(),
    })
periods = pd.DataFrame(period_rows).set_index("hours")
periods.round(4)
""")

md("""
It stays steady: about 99% of flags are right in every period. The final model gets a harder version of this test,
where it is retrained each time, and does worse in the last period. The README reports that result.
""")

# ---------------------------------------------------------------- 8
md("""
## 9. Compare other models

Is XGBoost the right choice? I try three other models, plus XGBoost with SMOTE, which invents extra fraud examples instead
of giving the real ones more weight. This cell takes most of the running time.
""")

code("""
logistic = Pipeline([
    ("fill", SimpleImputer(strategy="constant", fill_value=1)),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
])
logistic.fit(X_train, y_train)
score_model("Logistic regression", logistic.predict_proba(X_test)[:, 1])

forest = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=20,
                                class_weight="balanced_subsample", n_jobs=4, random_state=SEED)
forest.fit(X_train, y_train)
score_model("Random forest", forest.predict_proba(X_test)[:, 1])

lgbm = LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, min_child_samples=5,
                      scale_pos_weight=class_weight, n_jobs=N_JOBS, random_state=SEED, verbose=-1)
lgbm.fit(X_train, y_train)
score_model("LightGBM", lgbm.predict_proba(X_test)[:, 1])

# SMOTE cannot handle missing values, so fill them with -1 first
X_smote, y_smote = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(X_train.fillna(-1), y_train)
smote_model = XGBClassifier(max_depth=3, scale_pos_weight=1, n_jobs=N_JOBS).fit(X_smote, y_smote)
score_model("XGBoost + SMOTE", smote_model.predict_proba(X_test.fillna(-1))[:, 1])
del X_smote, y_smote
""")

code("""
pr_auc = pd.DataFrame(results).T["PR-AUC"].sort_values()

fig, ax = plt.subplots(figsize=(9, 4.5))
pr_auc.plot(kind="barh", ax=ax, color="#2e5c8a")
for position, value in enumerate(pr_auc):
    ax.text(value + 0.01, position, f"{value:.4f}", va="center", fontsize=9)
ax.set_xlabel("PR-AUC on the test hours (guessing scores about 0.02)")
ax.set_title("Model comparison")
ax.set_xlim(0, 1.1)
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
- **A perfect score is a warning.** The random forest scores 1.0000. Real fraud is never this easy. The simulator creates
  fraud by a simple recipe, and the models have found the recipe.
- **A model can fail without an error.** LightGBM scores 0.0338, about as bad as the 200,000 rule. I did not find out why.
  I would only have known by testing on later data.
- **I stay with XGBoost.** It is very close to the best, and its decisions are easier to explain than a forest's.
""")

md("""
### Did my cleaning choices change the result?
""")

code("""
# Choice 1: marking the unrecorded balances. Put the zeros back, rebuild the clues and train the same model again.
uncleaned = features.copy()
uncleaned.loc[sender_unrecorded, ["oldBalanceOrig", "newBalanceOrig"]] = 0
uncleaned.loc[recipient_unrecorded, ["oldBalanceDest", "newBalanceDest"]] = 0
uncleaned["errorBalanceOrig"] = uncleaned["newBalanceOrig"] + uncleaned["amount"] - uncleaned["oldBalanceOrig"]
uncleaned["errorBalanceDest"] = uncleaned["oldBalanceDest"] + uncleaned["amount"] - uncleaned["newBalanceDest"]

uncleaned_model = XGBClassifier(max_depth=3, scale_pos_weight=class_weight, n_jobs=N_JOBS)
uncleaned_model.fit(uncleaned.loc[in_training, MODEL_COLS], y_train)
uncleaned_scores = uncleaned_model.predict_proba(uncleaned.loc[~in_training, MODEL_COLS])[:, 1]
uncleaned_pr_auc = average_precision_score(y_test, uncleaned_scores)
print(f"PR-AUC with my cleaning {results['XGBoost, class-weighted']['PR-AUC']:.4f}, without it {uncleaned_pr_auc:.4f}")
del uncleaned

# Choice 2: keeping the zero-amount frauds. Leave them out of the test and score the same model again.
has_amount = (X_test["amount"] > 0).to_numpy()
no_zero_pr_auc = average_precision_score(y_test[has_amount], xgb_scores[has_amount])
zero_frauds = int((~has_amount).sum())
zero_caught = int((xgb_scores[~has_amount] >= operating_threshold).sum())
print(f"zero-amount frauds in the test: {zero_frauds}, caught: {zero_caught}")
print(f"PR-AUC without them: {no_zero_pr_auc:.4f}")
""")

md("""
Hardly, for XGBoost. I did not repeat the test for the other models.

- **Marking the unrecorded balances:** the score is 0.9989 with my cleaning and 0.9996 without it. So the cleaning did not make
  the model look better than it is. I still keep it, because a zero that means "not recorded" is not a real balance.
- **Keeping the zero-amount frauds:** the model catches all 10 in the test, but they are too few to matter. The score is 0.9989
  with or without them.

A score that stays near perfect whichever way I clean says more about the data than about me. PaySim is simulated, and its
frauds leave a pattern in the balances that real ones would not leave so clearly.
""")

# ---------------------------------------------------------------- 9
md("""
## 10. See what the model looks at

SHAP measures how much each input pushes a score up or down. A longer spread of dots means more influence.
""")

code("""
explainer = shap.TreeExplainer(model)
shap_sample = X_test.sample(2_000, random_state=SEED)
shap_values = explainer.shap_values(shap_sample)
importance = pd.Series(np.abs(shap_values).mean(axis=0), index=MODEL_COLS).sort_values(ascending=False)

shap.summary_plot(shap_values, shap_sample, show=False, max_display=9)
plt.title("What pushes the XGBoost score, 2,000 test transactions")
plt.tight_layout()
plt.savefig("figures/shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()
print(importance.round(2).to_string())
""")

md("""
The strongest input is the sender's balance after the transfer. That worries me: the model has learned "the account was
emptied", and an honest customer who closes an account would look the same. So the final model in `src/` leaves out the raw
balances. That only partly fixes it, because its other clues still show when an account was emptied.
""")

# ---------------------------------------------------------------- 10
md("""
## 11. Count the money

Now I compare every method by what an operator cares about: how much stolen money was flagged, and how many honest
customers were frozen by mistake.
""")

code("""
amount_test = X_test["amount"].to_numpy()
truth = y_test.to_numpy() == 1
total_fraud_value = amount_test[truth].sum()


def screen_outcome(flags):
    \"\"\"Count the frauds caught, their value, and the honest customers frozen.\"\"\"
    stopped = amount_test[flags & truth].sum()
    return {
        "frauds caught": int((flags & truth).sum()),
        "frauds missed": int((~flags & truth).sum()),
        "fraud value stopped": stopped,
        "share of fraud value stopped": stopped / total_fraud_value,
        "honest customers frozen": int((flags & ~truth).sum()),
        "honest value frozen": amount_test[flags & ~truth].sum(),
    }


impact = pd.DataFrame.from_dict({
    "No screening": screen_outcome(np.zeros(len(y_test), dtype=bool)),
    "Built-in flag (isFlaggedFraud)": screen_outcome(builtin_flag[~in_training].to_numpy() == 1),
    "200,000 TRANSFER rule": screen_outcome(rule.to_numpy() == 1),
    "Whole-balance rule": screen_outcome(whole_balance.to_numpy() == 1),
    f"XGBoost, 99%-precision cut-off ({operating_threshold:.2f})": screen_outcome(xgb_scores >= operating_threshold),
    f"XGBoost, cheapest cut-off ({cutoffs[cheapest]:.2f})": screen_outcome(xgb_scores >= cutoffs[cheapest]),
}, orient="index")
impact[["frauds caught", "frauds missed", "share of fraud value stopped", "honest customers frozen"]].round(4)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

flagged_share = impact["share of fraud value stopped"] * 100
flagged_share.plot(kind="barh", ax=axes[0], color="#2e5c8a")
for position, value in enumerate(flagged_share):
    axes[0].text(value + 1, position, f"{value:.1f}%", va="center", fontsize=9)
axes[0].set_xlim(0, 115)
axes[0].set_xlabel("Share of the stolen money flagged (%)")
axes[0].set_title("Stolen money flagged")

impact["honest customers frozen"].plot(kind="barh", ax=axes[1], color="#c0504d")
for position, value in enumerate(impact["honest customers frozen"]):
    axes[1].text(value + 100, position, f"{value:,}", va="center", fontsize=9)
axes[1].set_xlim(0, 24_000)
axes[1].set_yticklabels([])
axes[1].set_xlabel("Honest customers frozen")
axes[1].set_title("The cost: honest customers frozen")

plt.tight_layout()
plt.savefig("figures/fraud_value_by_screen.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
The 200,000 rule flags half of the stolen money but freezes 20,797 honest customers. The whole-balance
rule freezes nobody and flags 84.5% of the money. XGBoost flags 99.9% and freezes 2 at the cheaper cut-off.

So this is what the model is worth here: 63 more frauds than the simple rule. They are few but large, and hold about 15% of the
stolen money.

"Flagged" does not mean "recovered". About half of these frauds are cash-outs, where the money has already left by the time
the row can be scored.
""")

# ---------------------------------------------------------------- 11
md("""
## 12. Compare with the final model

This notebook is where I worked the idea out. The model I actually ship is trained by the scripts in `src/`.
""")

code("""
with open("outputs/holdout_metrics.json", encoding="utf-8") as handle:
    shipped = json.load(handle)
assert shipped["holdout_rows"] == len(X_test), "the final model should be tested on the same transfers"
print(f"final model: {shipped['frauds_caught']:,} of {shipped['holdout_frauds']:,} frauds caught, "
      f"{shipped['false_alarms']} false alarms")
""")

md("""
| | This notebook | Final model (`src/`) |
|---|---|---|
| Inputs | 9, including the raw balances | 5, without the raw balances |
| Settings | Mostly the defaults | Searched for on earlier data |
| Cut-off | Chosen on the test data | Chosen on data from before the test |
| Test over time | One model, four periods | Retrained four times, tested on the hours after each |

It catches slightly fewer frauds than this notebook, but it was tested more strictly.

## What I assumed

- A balance of 0 before and after a transfer means "not recorded". The data has no note confirming this.
- A missed fraud costs 10 times a false alarm. This only affects the cheaper cut-off in step 8.
- Hour 1 of the simulation is treated as 1 a.m., so "hour of day" may be shifted.
- Training stops at hour 490. I tested one split here, and the final model is tested on four.

## Limits

- **The data is simulated.** The scores say nothing about how accurate this would be on a real network.
- **A simple rule comes close.** With fraud this regular, a team could start with the whole-balance rule and lose little.
- **It knows one kind of fraud.** Almost every fraud here empties the account. A thief who leaves some money behind would
  probably not be caught.
- **It works after the transfer.** It needs the new balances, so it can flag but not block.
- **There is no customer history.** Almost every sender appears only once, so I could not use past behaviour, which a real
  fraud team would.

## What I would try next

Train without the raw balances from the start, then repeat the work on real transactions with customer history.
""")

md("""
### Save the results

The README and the notes are checked against this file.
""")

code("""
def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


packages = {}
for name in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "imbalanced-learn", "shap", "matplotlib", "seaborn"]:
    packages[name] = version(name)

notebook_results = {
    "provenance": {
        "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "runtime_minutes": round((time.time() - RUN_STARTED) / 60),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_code_changes": git("status", "--porcelain", "--", "src", "build_notebook.py") != "",
        "python": platform.python_version(),
        "packages": packages,
    },
    "data": {
        "transactions": n_rows,
        "frauds": n_fraud,
        "fraud_rate": n_fraud / n_rows,
        "by_type": by_type.reset_index().to_dict(orient="records"),
        "transfer_and_cash_out": len(features),
        "builtin_flag_flagged": int(flagged.sum()),
        "builtin_flag_recall": caught / n_fraud,
        "balance_patterns_pct": (balance_patterns * 100).round(2).to_dict(),
    },
    "split": {
        "split_step": SPLIT_STEP,
        "train_rows": len(X_train), "train_fraud_rate": y_train.mean(), "train_frauds": y_train.sum(),
        "test_rows": len(X_test), "test_fraud_rate": y_test.mean(), "test_frauds": y_test.sum(),
        "class_weight": class_weight,
        "model_inputs": MODEL_COLS,
    },
    "models": results,
    "cut_off": {
        "precision_floor": 0.99,
        "operating_threshold": operating_threshold,
        "precision": precision[best], "recall": recall[best],
        "frauds_missed": cm[1, 0], "false_alarms": cm[0, 1],
        "cost_ratio": COST_RATIO, "cheapest_threshold": cutoffs[cheapest],
        "cheapest_missed": missed[cheapest], "cheapest_false_alarms": false_alarms[cheapest],
        "real_fraud_rate": real_fraud_rate,
        "false_alarms_per_million_at_real_rate": false_alarms_per_million,
        "precision_at_real_fraud_rate": precision_at_real_rate,
    },
    "periods": periods.reset_index().to_dict(orient="records"),
    "impact": {"test_fraud_value": total_fraud_value, "screens": impact.to_dict(orient="index")},
    "shap_mean_abs": importance.to_dict(),
    "cleaning_check": {
        "pr_auc_without_marking_balances": uncleaned_pr_auc,
        "pr_auc_without_zero_amounts": no_zero_pr_auc,
        "zero_amount_frauds_in_test": zero_frauds,
        "zero_amount_frauds_caught": zero_caught,
    },
}


def to_plain_number(value):
    return value.item()   # json cannot store numpy numbers


os.makedirs("outputs", exist_ok=True)
with open("outputs/notebook_results.json", "w", encoding="utf-8") as handle:
    json.dump(notebook_results, handle, indent=2, default=to_plain_number)
print("saved outputs/notebook_results.json")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("Fraud_Detection_System.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote Fraud_Detection_System.ipynb with {len(cells)} cells")

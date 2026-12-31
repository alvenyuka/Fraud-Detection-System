# Technical notes

Definitions, scores and problems behind the [README](../README.md). The model on its own is described in the [model card](../MODEL_CARD.md).

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a simulator built from one month of mobile-money records in an African country. The file has 6,362,620 transactions over 743 hours, and 8,213 are fraud. All fraud is in `TRANSFER` and `CASH_OUT`, which leaves 2,770,409 rows.

| Period | Hours | Transfers | Frauds | Fraud rate |
|---|---|---:|---:|---:|
| Earlier | 1 to 490 | 2,638,273 | 5,459 | 0.21% |
| Later (test) | 491 to 743 | 132,136 | 2,754 | 2.08% |

## The checks against the model, later hours

| Method | Frauds caught | False alarms | Fraud value caught |
|---|---:|---:|---:|
| PaySim's own flag | 10 | 0 | 1.11% |
| Whole balance only | 2,688 | 0 | 84.54% |
| Two checks | 2,752 | 0 | 99.82% |
| Trained model | 2,742 | 3 | 99.98% |
| Wider check, 95% or more | 2,752 | 577 | 99.82% |

- **Two checks:** the amount equals the sender's balance before the transfer, or the amount is exactly 10,000,000 and the balance is at least that.
- **Wider check:** the amount is at least 95% of what the sender could send, which is the balance or 10,000,000, whichever is smaller.
- In hours 1 to 490 the two checks catch 5,427 of 5,459 frauds, also with no false alarms.

## If the thief leaves money behind

I take the 2,744 later frauds with an amount above zero and lower each amount. The sender keeps the difference, and the recipient gets less where that was recorded. `src/simple_rule.py` does this.

| Left behind | Two checks | Trained model | Wider check |
|---:|---:|---:|---:|
| 0% | 2,742 | 2,743 | 2,742 |
| 0.1% | 0 | 2,743 | 2,742 |
| 1% | 0 | 451 | 2,742 |
| 5% | 0 | 438 | 2,742 |
| 10% | 0 | 421 | 0 |

## The model over time

The model is retrained four times, each time on everything before the test hours. It chooses its cut-off from the last fifth of its training hours. The two checks never change.

| Test hours | PR-AUC | Cut-off | Model: precision | recall | Checks: caught | false alarms |
|---|---:|---:|---:|---:|---:|---:|
| 351-450 | 0.9974 | 1.0000 | 100.0% | 99.5% | 1,155 of 1,156 | 0 |
| 451-550 | 0.9996 | 0.8182 | 99.6% | 100.0% | 1,008 of 1,008 | 0 |
| 551-650 | 0.9939 | 0.9855 | 99.9% | 99.4% | 1,125 of 1,126 | 0 |
| 651-743 | 0.9974 | 0.0210 | 88.1% | 100.0% | 1,021 of 1,022 | 0 |

Precision is the share of flags that were fraud. Recall is the share of frauds that were flagged. The best cut-off moves from 0.0210 to 1.0000, so one fixed cut-off would need regular review.

![Two charts. On the later hours, precision and recall hardly change across a wide range of cut-offs. Over four periods, precision falls to 88% in the last](../figures/threshold_tradeoff.png)

`src/monitoring.py` compares later hours with the training hours using PSI, where 0.25 or more means a clear change. In hours 701 to 743 the share of the balance sent reaches 0.76.

## Problems I hit

- **The first model learned "the balance is now zero".** It flagged an account of 12 units that sent all 12. I took the raw balances out. That helped only partly, because "share of the balance sent" says the same thing. The 12-unit transfer still scores 0.8852, exactly the cut-off, so it is still flagged.
- **I tuned on hours I later reported.** Some tuning windows overlapped the test hours. Tuning now stops at hour 350, before any reported result.
- **I chose cut-offs on the test answers.** In the four-period test, each cut-off was picked using that period's own answers. It is now picked on earlier hours. `tests/test_pipeline_guards.py` checks both fixes.
- **I missed the second check for a long time.** Earlier versions compared the model with the whole-balance check only and said the model added 54 large frauds. Every one of the 66 frauds that check missed came from an account holding more than 10 million, and 64 of them were for exactly 10 million.

## Other limits

- I had seen the whole file in earlier versions. The checks come from hours 1 to 490, but I was not blind to the later hours.
- For a cash-out, the money has left before the model can score it. Cash-outs are half of the later frauds, 1,377 of 2,754.
- At the month's usual fraud rate, 0.30% of these two types, about 99.2% of the model's flags would be right.
- Costs of 1,000 for a missed fraud and 10 for a false alarm are my assumption.

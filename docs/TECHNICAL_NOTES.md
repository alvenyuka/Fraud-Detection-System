# Technical notes

Definitions, scores and problems behind the [README](../README.md). The model on its own is described in the [model card](../MODEL_CARD.md).

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a simulator built from one month of mobile-money records in an African country. The file has 6,362,620 transactions over 743 hours, and 8,213 are fraud. All fraud is in `TRANSFER` and `CASH_OUT`, which leaves 2,770,409 rows.

| Period | Hours | Transfers | Frauds | Fraud rate |
|---|---|---:|---:|---:|
| Earlier | 1 to 490 | 2,638,273 | 5,459 | 0.21% |
| Later (test) | 491 to 743 | 132,136 | 2,754 | 2.08% |

## The checks against the model, later hours

| Method | Frauds caught | Of those, moved money | False alarms | Fraud value caught |
|---|---:|---:|---:|---:|
| PaySim's own flag | 10 | 10 | 0 | 1.11% |
| Whole balance only | 2,688 | 2,678 | 0 | 84.54% |
| Two checks | 2,752 | 2,742 | 0 | 99.82% |
| Trained model | 2,742 | 2,742 | 3 | 99.98% |
| Trained model, gaps rounded | 2,742 | 2,742 | 94 | 99.98% |
| Model on before-transfer numbers | 2,753 | 2,743 | 393 | 99.99% |
| Wider check | 2,752 | 2,742 | 577 | 99.82% |

Ten of the 2,754 frauds have an amount of zero, so 2,744 moved money.

- **Two checks:** the amount equals the sender's balance before the transfer, or the amount is exactly 10,000,000 and the balance is at least that. In hours 1 to 490 they catch 5,427 of 5,459 frauds, with no false alarms.
- **Wider check:** the balance covers the amount, and the amount is at least 95% of the balance (or of 10,000,000, if that is smaller). 95% is a round number, not a tuned one. In hours 1 to 490 it stops 9,683 honest transfers.
- **Honest transfers the checks could have flagged:** only 14,397 of 129,382 in the later hours, and 259,194 of 2,632,814 in the earlier ones. In the rest, the amount is more than the recorded balance.
- **The second check had no chance to go wrong in the test.** No honest sender in the later hours holds 10 million.
- **Gaps rounded:** the same trained model, but the gap between each balance and what it should be is rounded to the cent. See "Problems I hit".
- **Before-transfer model:** the same settings and training hours, with only the amount, both opening balances and two ratios built from them.

## If the thief leaves money behind

I take the 2,744 later frauds that moved money and lower each amount. The sender keeps the difference and the recipient gets less, except where the file never changed that balance. Everything is rounded to the cent, as in the file. `src/simple_rule.py` does this.

| Left behind | Two checks | Trained model | Gaps rounded | Before-transfer model | Wider check |
|---:|---:|---:|---:|---:|---:|
| 0% | 2,742 | 2,742 | 2,742 | 2,743 | 2,742 |
| 0.1% | 0 | 432 | 2,742 | 2,743 | 2,742 |
| 1% | 0 | 149 | 446 | 1,174 | 2,742 |
| 4% | 0 | 145 | 434 | 1,164 | 2,742 |
| 6% | 0 | 139 | 429 | 1,155 | 0 |
| 10% | 0 | 137 | 416 | 1,134 | 0 |

Part of the trained model's fall is its rounding fault. With that corrected it still loses five in six at 1%. The before-transfer model holds up better, but loses more than half.

## The model over time

The model is retrained four times, each time on everything before the test hours. It chooses its cut-off from the last fifth of its training hours. The two checks never change. They were found in hours 1 to 490, so only the last two rows are a fair test of them.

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

- **The model reacts to rounding errors.** One input is how far the sender's balance is from what it should be. When that is 0, the computer sometimes stores a number like 0.00000000001, and the model reads it as a sign of an honest transfer. With that gap rounded to the cent, false alarms on the later hours go from 3 to 94, and the model catches more of the thieves who leave a little behind. The model in the demo still has this fault.

## Other limits

- I had seen the whole file in earlier versions. The checks come from hours 1 to 490, but I was not blind to the later hours.
- For a cash-out, the money has left before the model can score it. Cash-outs are half of the later frauds, 1,377 of 2,754.
- At the month's usual fraud rate, 0.30% of these two types, about 99.2% of the model's flags would be right.
- Costs of 1,000 for a missed fraud and 10 for a false alarm are my assumption.

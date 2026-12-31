# Model card: fraud model for PaySim

The model behind the [live demo](https://fraud-detection-alven.vercel.app). It scores a mobile-money transfer or cash-out just after it happens. Trained on 2 October 2026 by Alven Yuka.

## Before you use it

- **Two simple checks do as well on this data.** See the [README](README.md).
- **It reacts to rounding errors smaller than a cent.** With balances rounded to the cent, it wrongly flags 94 honest transfers, not 3.
- **Do not use it on real transfers.** It was trained on simulated data only.
- **It cannot block a transfer.** Two of its inputs need the balances afterwards.
- **It mostly recognises emptied accounts.** An honest person who sends everything can be flagged, and a thief who leaves 1% behind usually is not.

## How it works

| Part | Detail |
|---|---|
| Model | XGBoost, 35 trees of depth 4. Settings chosen by 40 trials on hours 1 to 350 |
| Training | Hours 1 to 392 |
| Probabilities and cut-off | Hours 393 to 490, isotonic calibration. A missed fraud counts 100 times a false alarm, which gives a cut-off of 0.8852 |
| Test | Hours 491 to 743: 132,136 transfers, 2,754 frauds |

| Input | Meaning | Share of influence (SHAP) |
|---|---|---:|
| `orig_balance_discrepancy` | How far the sender's balance is from what it should be | 51.8% |
| `orig_drain_ratio` | Share of the sender's balance sent | 25.1% |
| `dest_amount_ratio` | Amount compared with the recipient's balance | 14.7% |
| `amount` | Amount sent | 4.5% |
| `dest_balance_discrepancy` | How far the recipient's balance is from what it should be | 3.9% |

## Results

| Measure | Later hours |
|---|---:|
| Frauds caught (recall) | 2,742 of 2,754 (99.6%) |
| False alarms | 3 |
| Flags that were fraud (precision) | 99.9% |
| PR-AUC | 0.9984 |
| Brier score | 0.000131 |

## Made-up transfers

`src/scenarios.py` scores transfers from an account holding 10,000 to one holding 2,000:

| Transfer | Score |
|---|---:|
| Sends 99% of the balance | 0% |
| Sends all of it, and it arrives | 90.2% |
| Sends all of it, and none arrives | 99.2% |
| Sends half, and none arrives | 0% |

I tried adding a rule for money that never arrives. It raised many more false alarms on the earlier hours, so I dropped it. I did not keep that script, so I give no figures.

## Technical details

- The number of threads is fixed at 4, because XGBoost picks its random rows separately in each thread.
- `src/predict.py` warns if scikit-learn or XGBoost differ from the versions that saved the model.
- The demo uses a copy of the model in plain Python (`api/score.py`). `tests/test_export_parity.py` checks both give the same score on 20,000 made-up transfers.

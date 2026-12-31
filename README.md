# Do you need a model to catch mobile-money fraud?

A thief gets into your mobile-money account and sends everything to a stranger. I trained a model to spot that, using 6.36 million simulated transactions. It caught 2,742 of 2,754 frauds and wrongly stopped 3 honest transfers.

Then I tried two simple checks. They caught **2,752, with no false alarms**.

[![tests](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml)

![Bar chart of frauds caught out of 2,754. PaySim's own flag caught 10, checking only for the whole balance 2,688, the two checks 2,752 and the trained model 2,742](figures/caught_by_method.png)

**Try the model:** [fraud-detection-alven.vercel.app](https://fraud-detection-alven.vercel.app). Type in a transfer and see its score.

## The two checks

1. Does the transfer send the whole balance?
2. Does it send exactly 10 million, the most the simulator allows at once?

I found both patterns in the first 490 hours of the data and tested them on the next 253. The first is the strongest: 97.9% of the earlier frauds emptied the account to the last unit, and not one of 2.6 million honest transfers did.

The checks have another advantage. They need only the amount and the balance *before* the transfer, so they could stop it. My model also needs the balances afterwards, when the money has already moved.

## Why I don't trust the high scores

A result this good made me suspicious, so I changed one thing. What if the thief leaves 1% of the money behind?

![Bar chart. When the thief takes everything, all three methods catch 99.9%. When the thief leaves 1% behind, the two checks catch none, the model 16%, and a wider check for 95% of the balance or more 99.9%](figures/one_percent_left.png)

The two checks caught nothing, and the model caught 16%. Both had learned one habit of the simulated thieves, not fraud in general.

A wider check, "sends 95% or more of the balance", still caught 99.9%. But it also stopped 577 honest transfers, or 4 to 5 in every 1,000.

**What I would do with this:** start with the wider check, and ask the customer to confirm with their PIN again instead of freezing the money. I would train a model once there was real data with customer history.

## How I got there

1. **Inspected the data.** Nothing was missing or repeated, but the balances often made no sense. Nine in ten honest transfers sent more than the sender had.
2. **Cleaned it.** Fraud only happens in transfers and cash-outs, so I kept those two types: 2,770,409 rows. I marked the strange balances and kept the rows, because dropping them would have removed most honest transfers.
3. **Set the later hours aside** before looking for patterns.
4. **Built the checks, then the model.** The model is XGBoost, which combines many small decision trees.
5. **Tested both** on 132,136 later transfers, and again with the thief's habit changed.

The [notebook](https://nbviewer.org/github/alvenyuka/Fraud-Detection-System/blob/main/Fraud_Detection_System.ipynb) shows every step.

## Choices I made

- **I count frauds caught and honest people stopped, not accuracy.** Only 0.13% of transactions are fraud, so a model that never flags anything would be 99.87% accurate.
- **I tested on later hours instead of a random sample.** A fraud team can only learn from the past.
- **I say the checks win, rather than hiding them behind the model.** They catch more frauds here and are easier to explain.

## Limits

- The data comes from a simulator called PaySim. I would not expect scores like these at a real company.
- No honest customer in the data empties an account. In real life people do, so the first check would raise false alarms.
- The 1% test is my own change to the data. It shows a weakness, not how real thieves behave.
- The model caught slightly more of the money, 99.98% against 99.82%, because the checks missed one large fraud.
- Ten of the frauds the checks caught had an amount of zero, which looks like a fault in the simulator.

<a name="reproduce"></a>

## Run it yourself

You need Python 3.12 or later, and the [PaySim file from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) saved in `data/`.

```bash
pip install -r requirements.txt
make test       # runs the tests, no data needed
make checks     # compares the two checks with the model
make train      # trains the model again
```

Start with `Fraud_Detection_System.ipynb`. The checks are in `src/simple_rule.py` and the model is in `src/train.py`. Every score, and the mistakes I fixed along the way, are in the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT, see [LICENSE](LICENSE). Data: PaySim, by Lopez-Rojas, Elmir and Axelsson (2016).

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)

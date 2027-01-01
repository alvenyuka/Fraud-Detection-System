# Do you need a model to catch mobile-money fraud?

A thief gets into your mobile-money account and sends everything to a stranger. I trained a model to spot that, using 6.36 million simulated transactions. It caught 2,742 of 2,754 frauds and wrongly flagged 3 honest transfers.

Then I tried two simple checks. They did just as well: **2,752 caught, with no false alarms**. The 10 extra were transfers of zero, so I call it a tie.

[![tests](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml)

![Bar chart of frauds caught out of 2,754. PaySim's own flag caught 10, checking only for the whole balance 2,688, the two checks 2,752 and the trained model 2,742](figures/caught_by_method.png)

**Try the model:** [fraud-detection-alven.vercel.app](https://fraud-detection-alven.vercel.app). Type in a transfer and see its score.

## The two checks

1. Does the transfer send exactly the whole balance?
2. Does it send exactly 10 million, from an account that holds at least that much? No thief in the earlier hours took more.

I found both patterns in the first 490 hours of the data and tested them on the next 253. The first is the strongest: 97.9% of the earlier frauds sent the balance to the last unit, and none of 2.6 million honest transfers did.

The checks have one advantage. They need only the amount and the balance *before* the transfer, so they could stop it. My model also needs the balances afterwards, when the money has already moved. When I trained a model on the "before" numbers only, it raised 393 false alarms.

## Why I don't trust the high scores

A result this good made me suspicious, so I changed one thing. What if the thief leaves a little money behind?

![Bar chart. When the thief takes everything, all three methods catch 99.9%. When the thief leaves 1% behind, the two checks catch none, the model 5% and the wider check 99.9%. When the thief leaves 10% behind, the model catches 5% and both kinds of check none](figures/thief_leaves_some.png)

With 1% left behind, the two checks caught nothing and the model caught 5%, or 16% once I corrected a rounding fault (see Limits). The model trained on the "before" numbers held up better, at 43%, but still missed more than half. The high scores came mostly from one habit of the simulated thieves.

I also tried a wider check: flag a transfer the balance covers, if it sends 95% or more of it. That survives the 1% trick, but it only moves the line. A thief who leaves 10% gets past it every time. It also stopped 577 honest transfers, about 1 in 25 of those the balance covered.

**What I take from this:** a fixed rule or a model trained on one kind of theft is easy to get around. Before building a bigger model, I would ask for a company's own data with customer history, and use the simple checks as the score to beat.

## How I got there

1. **Inspected the data.** Nothing was missing or repeated, but the balances often made no sense. Nine in ten honest transfers sent more than the sender had.
2. **Cleaned it.** Fraud only happens in transfers and cash-outs, so I kept those two types: 2,770,409 rows. I marked the strange balances and kept the rows, because dropping them would have removed most honest transfers.
3. **Split by time.** I looked for patterns in the earlier hours and kept the later ones for the test.
4. **Found the two checks** in the earlier hours, to compare with the model. They come first here because they are simpler, but I had already built the model when I found them.
5. **Trained the model.** It is XGBoost, which combines many small decision trees. It sees five numbers: the amount, how far each side's balance is from what it should be, the share of the balance sent, and the amount compared with what the recipient had. I left out the raw balances, because the first version learned "the balance is now zero". That helped only partly, since the share of the balance sent says much the same.
6. **Set the cut-off.** The model learned from hours 1 to 392. Hours 393 to 490 decided how high a score must be to raise a flag, counting a missed fraud as 100 times worse than a false alarm. That number is my assumption.
7. **Tested both** on 132,136 later transfers, and again with the thief's habit changed.

The [notebook](https://nbviewer.org/github/alvenyuka/Fraud-Detection-System/blob/main/Fraud_Detection_System.ipynb) shows every step.

## Choices I made

- **I count frauds caught and false alarms, not accuracy.** Only 0.13% of transactions are fraud, so a model that never flags anything would be 99.87% accurate.
- **I tested on later hours instead of a random sample.** A fraud team can only learn from the past.
- **I report the checks beside the model, not only the model.** They catch as much here and are easier to explain.

## Limits

- The data comes from a simulator called PaySim. I would not expect scores like these at a real company.
- The checks look better here than they would in real life. Most honest transfers in the data are for more than the sender's balance, which a bank would refuse, and none is for exactly the balance.
- Leaving money behind is my own change to the data. It shows a weakness, not how thieves behave.
- The model's 3 false alarms are partly luck. It reacts to calculation errors far smaller than a cent. With those removed, it wrongly flags 94. The model in the demo still has this fault.
- I had seen the whole file in earlier versions of this project, so the later hours were not a blind test.
- The model caught slightly more of the money, 99.98% against 99.82%, because the checks missed one large fraud.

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

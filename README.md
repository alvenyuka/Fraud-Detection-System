# Mobile-Money Fraud Detection

This project spots fraudulent mobile-money transfers so that a fraud team can act on them quickly. I built it on 6.36 million simulated transactions.

[![tests](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Fraud-Detection-System/actions/workflows/ci.yml)

![Bar chart of fraud money flagged on the test data: the simulator's built-in rule flags 1.1%, the model flags 99.98%](figures/fraud_value_stopped.png)

**Try it:** [fraud-detection-alven.vercel.app](https://fraud-detection-alven.vercel.app). Type in a transfer and see its fraud score.

## The problem

Imagine someone gets into your mobile-money account and sends your whole balance to a stranger. If the fraud team misses it, you lose the money. If they freeze an honest transfer by mistake, someone who did nothing wrong is locked out of their own cash. I wanted a check that catches as much fraud as possible while bothering very few honest people.

## What I found

I trained the model on earlier transactions and tested it on 132,136 later ones it had never seen. Of those, 2,754 were fraud.

**1. How much fraud does it catch?** It caught 2,742 of the 2,754.

**2. How many honest customers does it bother?** Only 3 honest transfers were flagged in that test.

**3. Is it better than a simple rule?** Yes, but by less than I expected. The rule that comes with the data caught only 10. A rule I found myself, "flag it when the whole balance was sent", caught 2,688 with no false alarms. The model adds 54 more frauds. They are large ones, and without them about 15% of the stolen money would go unflagged.

**4. Does it stay good over time?** Not fully. I also split the data into four periods. For each one, I retrained on everything before it and tested again. In the last, only 88.1% of the flagged transfers were really fraud. The cut-off for raising a flag would need regular review.

**Please read these results with care.** The data comes from a simulator called PaySim, and its fraud follows a few fixed patterns. I would not expect scores this high at a real mobile-money company.

## How I built it

1. I inspected the data. Nothing was missing or repeated, but many accounts showed a balance of zero both before and after money moved, which cannot be right. A few frauds had an amount of zero.
2. I cleaned it. In the notebook I marked those zeros as "not recorded", kept every row and tested whether it changed the result. It hardly did. The final model uses the balances as they came.
3. I explored it. Fraud only happened in transfers and cash-outs, so I kept those two. In 97.82% of frauds, the sender's entire balance was taken.
4. I turned the clues into five numbers, such as "what share of the balance was sent?"
5. I trained an XGBoost model, which combines many small decision trees, on the past and tested it on the future.
6. I set the cut-off for a flag by cost, assuming a missed fraud is 100 times worse than checking an honest transfer.

The [notebook](https://nbviewer.org/github/alvenyuka/Fraud-Detection-System/blob/main/Fraud_Detection_System.ipynb) goes through the analysis with every chart and output.

![Bar charts of transactions by type: transfers are fewer than payments and cash-outs but move the most money](figures/transactions_by_type.png)

## Choices I made

- **I count frauds caught rather than accuracy.** Only 0.13% of transactions are fraud, so a model that never flags anything would look almost perfect.
- **The test uses later transactions instead of a random sample.** Fraud changes over time, so the fair test is the future.
- **The model compares balances and does not use them directly.** My first one learned that "balance is now zero" means fraud, and it flagged an innocent account holding 12 units. The change helped but did not fully fix it.

## Limits

- It checks a transfer after it goes through, so it cannot block one. With a cash-out, the money has already left.
- It only recognises accounts that were emptied. In my tests, a transfer of 99% of the balance scored 0%, so a thief who leaves a little behind gets past it.
- An honest customer who sends their full balance can still be flagged.

<a name="reproduce"></a>

## How to run it

You need Python 3.12 or later, and the [PaySim file from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) saved in `data/`.

```bash
pip install -r requirements.txt
make test       # runs the tests, no data needed
make train      # trains the model and prints the results
```

## Where things are

Start with `Fraud_Detection_System.ipynb`. The final model's code is in `src/`, and the web page is in `api/` and `demo/`. For the full method, all the metrics and the mistakes I fixed, see the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT, see [LICENSE](LICENSE). Data: PaySim, by Lopez-Rojas, Elmir and Axelsson (2016).

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)

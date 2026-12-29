# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). A change to any figure
in `outputs/`, `dashboard/data/` or the model is a new minor version at least. A
version's date is the day its code was finished; its tag is created when the pull
request that carries it is merged.

## [Unreleased]

### Changed

- `README.md` is a short plain-English front page. The previous README is now `docs/TECHNICAL_NOTES.md`.
- `Fraud_Detection_System.ipynb` is shorter: 62 cells instead of 219, in twelve steps. It now starts by inspecting
  and cleaning the data, and tests whether the cleaning choices change the result. Model figures are
  unchanged, and `outputs/notebook_results.json` gains a `cleaning_check` section.
- A rule I found in the data, "the whole balance was sent", replaces the two-question tree as the score to beat. It catches
  2,688 of 2,754 test frauds with no false alarms, so the model's own gain is smaller than the first README suggested.
- All charts are in `figures/`; the separate `figs/` folder is gone. Seven charts nothing linked to were dropped.

## [1.1.0] - 2026-10-25

The notebook becomes a guided build a newcomer can follow cell by cell. No model figure changes:
`model/`, `api/`, `figures/`, `figs/`, `dashboard/data/` and `outputs/holdout_metrics.json` are identical to
1.0.0, and `outputs/notebook_results.json` differs only in its run record.

### Changed

- `Fraud_Detection_System.ipynb` (written by `build_notebook.py`) is rebuilt in three parts, Prepare Data, Build
  Model and Communicate Results, of 61 numbered steps. Each step has one instruction, a Concept line, one small
  code cell, printed output and a Check your work cell (63 in all) that stops the run if the step went wrong.
- Every top-level statement in a code cell has a comment describing its own line (558 of 558), as does every statement nested inside them (77 of 77); no comment
  text repeats except the "Check your work" header.
- Notebook wording: it opens by saying real-world performance is unproven; XGBoost is the model carried
  forward, not the best scorer (the random forest is higher); LightGBM's failure is not given an untested
  cause; the balance fingerprint is read the right way round; both notebooks' costs are named as assumptions;
  PSI, walk-forward validation and calibration are explained and added to the glossary; a limitation notes the
  notebook's model is tested on one later window without retraining.
- The notebook was executed on the full PaySim file at commit 527a0b0 in 30 minutes; the run record names
  that commit with no uncommitted code. (Rebuilt and re-executed again 2026-10-30 after this entry's code
  changes landed without a matching run; the run record now matches what build_notebook.py at this commit
  actually produces.)
- Second review: the honest 0.99 fingerprint correlation is explained by honest senders with a recorded balance
  who send more than it (a new step prints and checks that share); the tree's sender rule is said to pass
  unrecorded senders too; `orig_drain_ratio` is named as still carrying the "account emptied" signal; the label
  follows from the ledger errors with the raw balances, not from the errors alone; class-weighted outputs are
  called scores, with calibration, isotonic regression and log-odds defined where first used; every statement
  inside a loop, function, with or try block also has its own comment.
- `docs/METHODOLOGY.md`: the holdout fraud rate is compared with the 0.30% TRANSFER and CASH_OUT rate (about 7
  times), the notebook comparison adds the tree and baseline rows and cites the run of record, and the test count
  is 73 with no skip.
- `tests/test_readme_numbers.py` takes the fingerprint correlations (0.99, 0.09, 0.65) from the notebook's
  printed output instead of the chart.

## [1.0.0] - 2026-10-25

The first versioned state of the project. Everything below was built before versioning started; the
commit history holds the detail.

### Added

- Time-split XGBoost model on PaySim TRANSFER and CASH_OUT transactions (fit on hours 1 to 392, calibrated on
  393 to 490, scored on 491 to 743), with a threshold picked on the calibration hours from two assumed costs:
  1,000 units per missed fraud and 10 per false alarm (`src/features.py`).
- Holdout result: 2,742 of 2,754 frauds caught, 3 honest transfers frozen, PR-AUC 0.9984, 99.98% of fraud value
  stopped (`outputs/holdout_metrics.json`, `dashboard/data/business_impact.json`).
- Walk-forward validation over four later windows (PR-AUC 0.9971), PSI drift monitoring, SHAP shares and
  scenario probes, all written to `dashboard/data/`.
- Standard-library port of the model (`api/score.py`) behind the live demo, with a parity test against the
  pickle.
- `tests/test_readme_numbers.py`: every number in the README's prose, tables and image descriptions is read in
  reading order and compared with an expected list. Each expected number is formatted from a committed output
  file (`outputs/holdout_metrics.json`, `dashboard/data/*`, `outputs/notebook_results.json`, the metrics stored
  in the model file), read from a setting in `src/`, tied to a committed notebook chart, found in
  `MODEL_CARD.md` as history, or listed as a fixed wording number with its reason. A mistyped number anywhere
  fails. The README's test count must match `tests/`.
- This changelog and a pull request template.

### Fixed

- Two leaks found in an audit: tuning windows that overlapped reporting windows, and walk-forward thresholds
  chosen on the test rows. `tests/test_pipeline_guards.py` guards both.
- The balance-drain shortcut through the raw balance columns, guarded by `tests/test_features.py`.
- README: Results opens by saying every figure comes from a simulator, so performance on a real operator's
  transfers is unproven; PR-AUC is listed first; the precision bullet gives the 99.2% expected at the whole
  simulation's lower fraud rate; the threshold step names both assumed costs and where they are set; the flat
  result from 0.5 to 0.8852 cites `dashboard/data/threshold_cost_curve.csv`; Limits no longer says the method
  "carries over" to real data; the balance-fingerprint caption reads the chart the right way round (the 0.99
  comes from honest senders with a recorded balance who send more than it; fraud shows on the recipient side,
  0.65).
- Demo Limits card: precision at the simulator's fraud rate uses the TRANSFER and CASH_OUT rate (0.30%, about 23
  false alarms per million, 99.2% precision, from `dashboard/data/business_impact.json`) instead of the
  all-types 0.13%. Text only; the live page changes after a redeploy.

### Changed

- `.gitignore` now lists `.pytest_cache/`.

[Unreleased]: https://github.com/alvenyuka/Fraud-Detection-System/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/alvenyuka/Fraud-Detection-System/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/alvenyuka/Fraud-Detection-System/releases/tag/v1.0.0

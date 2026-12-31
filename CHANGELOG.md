# Changelog

## Unreleased

- Two simple checks are compared with the model. On frauds that moved money it is a tie, 2,742 of 2,744 each. The checks raise no false alarms, against 3.
- New test of a thief who leaves 1% behind. The model drops to 149 of 2,744 and the checks to 0.
- Found that the model reacts to calculation errors far smaller than a cent. With those removed, false alarms go from 3 to 94. The model has not been changed yet.
- The notebook is much shorter, finds the pattern on the earlier hours only, and trains the same model the demo uses.
- One set of technical notes replaces two, and the README and model card are shorter.
- The model, its settings and the demo have not changed.

## 1.1.0, 25 October 2026

- The notebook became a step-by-step guide. No model figure changed.

## 1.0.0, 25 October 2026

- First numbered version. It uses the model trained on 2 October 2026: 35 trees, with calibration and the cut-off taken from hours 393 to 490.
- Before this I fixed two mistakes that flattered the results: tuning on hours I later reported, and choosing cut-offs on the test answers.

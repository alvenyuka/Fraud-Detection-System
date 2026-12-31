# Changelog

## Unreleased

- Two simple checks are compared with the model. They catch 2,752 of 2,754 frauds with no false alarms, against 2,742 and 3.
- New test of a thief who leaves a little money behind. The model drops to 451 of 2,744.
- The notebook is much shorter, finds the pattern on the earlier hours only, and trains the same model the demo uses.
- One set of technical notes replaces two, and the README and model card are shorter.
- The model, its settings and the demo have not changed.

## 1.1.0, 25 October 2026

- The notebook became a step-by-step guide. No model figure changed.

## 1.0.0, 25 October 2026

- First numbered version. It uses the model trained on 2 October 2026: 35 trees, with calibration and the cut-off taken from hours 393 to 490.
- Before this I fixed two mistakes that flattered the results: tuning on hours I later reported, and choosing cut-offs on the test answers.

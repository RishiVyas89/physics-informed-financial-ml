# Absolute-return Hurst evaluation

We compared conventional Ridge with Ridge plus 252- and 504-day rolling
DFA Hurst features computed from absolute daily log returns. Both models
used the same dates and selected alpha = 1000 on the validation split.

Across four development walk-forward folds (1,008 forecast dates),
pooled RMSE fell from 0.014593 to 0.014537 (0.38%).

On the original 750 test dates (2023-03-29 to 2026-03-25):

| Metric | Conventional Ridge | Ridge + absolute-return Hurst | Paired DM p-value |
|---|---:|---:|---:|
| RMSE | 0.009039 | 0.009005 | 0.3933 (MSE loss) |
| MAE | 0.005607 | 0.005533 | 0.1246 |
| QLIKE | 0.382570 | 0.398405 | 0.0301 |

RMSE and MAE fell by 0.38% and 1.32%. QLIKE rose by 4.14%.
After Holm adjustment across the three paired tests, none met the
5% significance threshold. The original test period had previously been
examined for the conventional baseline.

Reproduce with `python python/evaluate_hurst_holdout.py` after generating
the augmented dataset with `python python/build_hurst_features.py`.

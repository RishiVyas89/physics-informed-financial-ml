# Development results

Ridge had lower pooled RMSE than tuned XGBoost in all ten feature-matched comparisons. Absolute Hurst (X3) was the only augmentation to improve XGBoost RMSE under both protocols. Relative to tuned X1, it reduced RMSE by **3.56%** and variance QLIKE by **21.67%**, while MAE rose from 0.008622 to 0.008660. Under fixed settings its RMSE improvement was 2.64%.

**None of the 228 paired DM tests passed global Holm correction at 5%.** The bootstrap intervals below are pointwise and conditional on fitted forecasts. The extreme-volatility findings use retrospective membership. The original test period was previously evaluated for Hurst alone in the physics phase and remains excluded from further development.

[Methods and clean-checkout instructions](methodology.md) · [Reproducibility manifest](reproducibility.json) · [Accepted audit and corrections](audit.md)

| Added to the eight conventional inputs | Tuned RMSE | Tuned MAE | Tuned QLIKE | RMSE change vs X1 | Fixed RMSE | Matched Ridge RMSE |
|---|---:|---:|---:|---:|---:|---:|
| X1 Conventional only | .016437 | .008622 | .749262 | — | .016413 | .014593 |
| X2 All Hurst | .016740 | .009008 | .809938 | +1.85% | .016730 | .014934 |
| X3 Absolute Hurst | .015852 | .008660 | .586916 | −3.56% | .015981 | .014529 |
| X4 All permutation entropy | .017229 | .009685 | .711087 | +4.82% | .016478 | .015275 |
| X5 Absolute permutation entropy | .016732 | .008660 | .730605 | +1.80% | .017428 | .014622 |
| X6 All diffusion | .016685 | .008855 | .721441 | +1.51% | .017117 | .014786 |
| X7 Raw diffusion | .016640 | .008800 | .706810 | +1.23% | .016850 | .014541 |
| X8 Absolute Hurst + absolute entropy | .017079 | .009458 | .659096 | +3.91% | .016691 | .014384 |
| X9 X8 + raw diffusion | .016738 | .009422 | .658442 | +1.83% | .017066 | .014437 |
| X10 All physics | .016927 | .008938 | .726994 | +2.98% | .016911 | .015666 |

## Tuning and forecast audit

The additional 1,728 inner fits and 36 final refits produced 9,072 new forecasts. The audit replayed all saved refits, checked each winner against its 48 trial records and verified the 1,008 reused X1 forecasts against the archived values. All ten configurations scored the same dates, folds and targets. Zero forecasts required the QLIKE floor across the tuned, fixed and matched Ridge configurations.

## Paired inference

X3 lowered RMSE in folds 1, 2 and 4. For X3 versus X1, raw two-sided DM p-values for squared error rose from .0357 at lag 4 to .1361 at lag 40. For QLIKE they ranged from .0053 to .0454. The minimum Holm-adjusted p-value across the full family was .10065, for higher MAE with X4 versus X1. All adjusted p-values for X3 versus X1 were 1.0.

| Within-fold block length | 95% interval for X3 − X1 RMSE | 95% interval for X3 − X1 QLIKE |
|---:|---:|---:|
| 5 | [−.000905, −.000098] | [−.272289, −.054638] |
| 20 | [−.000898, +.000043] | [−.272459, −.033820] |
| 60 | [−.000848, +.000053] | [−.230772, −.054987] |

All three pointwise MAE intervals included zero. Ridge had lower RMSE in all ten matched comparisons and lower MAE in nine. XGBoost had lower QLIKE for four configurations (X1, X5, X6 and X7). The strongest Ridge RMSE was .014384 for absolute Hurst plus absolute entropy. The lowest Ridge QLIKE was .491398 for all physics. Model rankings depend on the target loss.

## Fixed control, regimes and extreme misses

Under the existing fixed tree settings, X3 lowered RMSE by 2.64% relative to the conventional control. QLIKE fell from .707559 to .582953 while MAE rose from .008632 to .009009. The direction of the RMSE gain survived this control, although its magnitude depended on the training procedure.

On 140 retrospectively identified extreme realized-volatility observations, X3 lowered QLIKE from 3.330370 to 2.332999 and MAE from .027951 to .026662. Its 99th-percentile absolute error across all dates fell from .055850 to .048017. In the low trailing-volatility regime (129 dates), X3 increased MAE from .004994 to .005602 despite lower QLIKE. The medium and high regimes contained 229 and 650 dates. Every model's largest absolute miss occurred at a forecast origin between 9 and 11 March 2020. Overlapping target windows make adjacent extremes dependent.

## Model explanations

Native TreeSHAP reconstructed all tuned scoring predictions, including the replayed X1 baseline. In X10, M10 and past five-day volatility had the largest mean absolute contributions (.003407 and .002302). Absolute-return permutation entropy at window 504 and embedding dimension 4 ranked third (.001906). Its mean signed contribution declined from +.006323 in its lowest observed quartile to −.000091 in its highest. This is a pooled scoring-sample pattern across four fitted models.

The largest mean absolute X10 interaction was between that entropy feature and 504-day absolute Hurst (.000195 per off-diagonal entry). Despite using both features, X10 had higher RMSE than X1. A large attribution documents model behavior and does not establish incremental forecasting value. Correlated rolling measurements, four scoring folds, repeated development analyses and the concentration of extreme errors limit interpretation. Independent confirmation would require observations outside this development exercise.

The final audit corrected session distances in HAC and split bootstrap sampling at the five-session purge inside fold 2. Eleven of 171 pointwise intervals changed whether they included zero. See [the implementation audit](audit.md) for the affected contrasts and the limits of the 60-session intervals.

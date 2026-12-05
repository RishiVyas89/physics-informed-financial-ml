
# Rolling Permutation Entropy and Combined Physics Features

## 1. Objective

Investigate whether permutation entropy captures temporal
complexity in financial returns and provides complementary
information for five-day realized volatility forecasting.

The study also examines whether combining ordinal complexity
with DFA Hurst features improves forecasting performance.

## 2. Implementation

Normalized Bandt-Pompe permutation entropy was implemented
in Python using NumPy and pandas.

The estimator uses ordinal patterns obtained through stable
sorting, with normalization by the logarithm of m factorial.

All rolling permutation entropy features use strictly
past-only observations with a one-trading-day lag.

## 3. Synthetic Validation

The implementation was validated using:

- Monotonic and constant sequences
- Gaussian white noise
- Periodic sinusoidal signals
- Stationary AR(1) processes
- Periodic and chaotic logistic maps
- Noise-contaminated periodic signals
- Exact balanced ordinal patterns
- Monotonic transformation invariance
- Non-unit embedding delays
- Invalid-input rejection
- Rolling alignment checks
- Present and future perturbation tests

All mathematical and causal validation checks passed.

For embedding dimension 4:

| System | Permutation entropy |
|---|---:|
| Monotonic | 0.000000 |
| Periodic logistic map | 0.218104 |
| Periodic sine | 0.342918 |
| Chaotic logistic map | 0.737309 |
| AR(1), phi=-0.9 | 0.836069 |
| AR(1), phi=0.9 | 0.951634 |
| Gaussian white noise | 0.999724 |

Entropy decreased as the magnitude of AR(1) dependence
increased. Adding Gaussian noise to a periodic signal
increased permutation entropy towards one.

## 4. Finite-Sample Analysis

Monte Carlo experiments used 200 independent Gaussian
white-noise realizations per configuration.

Candidate windows were 63, 126, 252, 504 and 1008 observations,
with embedding dimensions 3, 4, 5 and 6.

Selected results:

| Window | Dimension | Mean PE | Bias | RMSE |
|---:|---:|---:|---:|---:|
| 252 | 3 | 0.996128 | -0.003872 | 0.004901 |
| 252 | 4 | 0.987046 | -0.012954 | 0.013675 |
| 252 | 5 | 0.945618 | -0.054382 | 0.054973 |
| 252 | 6 | 0.803641 | -0.196359 | 0.196438 |
| 504 | 3 | 0.998133 | -0.001867 | 0.002375 |
| 504 | 4 | 0.993647 | -0.006353 | 0.006740 |

Dimensions 3 and 4 were retained for financial experiments.

## 5. Financial Feature Generation

Eight rolling permutation entropy features were generated:

- pe_r_252_m3
- pe_r_252_m4
- pe_r_504_m3
- pe_r_504_m4
- pe_abs_r_252_m3
- pe_abs_r_252_m4
- pe_abs_r_504_m3
- pe_abs_r_504_m4

Embedding delay was fixed at one trading day.

The original S&P 500 price history and log-return
calculation were preserved.

The development dataset contains 2990 observations:

- Training: 2429
- Validation: 556
- Purged: 5
- Test: 0

After matching complete physics features:

- Training: 1946
- Validation: 556
- Total supervised observations: 2502
- First complete date: 2013-04-08
- Last development date: 2023-03-21

The original test period remains excluded from this study's
feature development and forecasting experiments.

## 6. Market Dynamics

Training-only analysis found that signed-return entropy
was consistently below the corresponding finite-sample
Gaussian white-noise means.

For signed returns with window 504 and dimension 3,
43.17% of rolling windows fell below the synthetic
white-noise fifth percentile.

Absolute-return entropy remained close to the
white-noise benchmark.

The strongest observed Spearman correlation with future
five-day realized volatility was -0.237133 for signed
returns with window 504 and dimension 3.

These findings are descriptive rather than formal
statistical evidence because rolling windows overlap.

## 7. COVID-19 Case Study

Mean past five-day realized volatility increased from
0.015658 in 2019 to 0.083930 during the COVID shock window.

For window 252 and dimension 3:

| Period | Signed PE | Absolute PE |
|---|---:|---:|
| Pre-COVID | 0.986104 | 0.997049 |
| COVID shock | 0.997460 | 0.994854 |
| Post-shock | 0.995783 | 0.992140 |

Signed-return entropy increased while absolute-return
entropy declined during the shock.

The long rolling windows prevent these changes from
being attributed exclusively to the crisis.

## 8. Forecasting Methodology

Ridge regression was evaluated using:

- Four expanding chronological outer folds
- 252 scoring observations per fold
- Five-observation gaps between fit and score partitions
- Nested chronological regularization selection
- Training-only feature standardization
- Matched forecast dates across all configurations

The original five-day purge was preserved.

A total of 1008 development forecast observations
were evaluated per model.

For the combined analysis, existing Hurst features
were shifted by one trading day to match the strictly
past-only permutation entropy convention.

Original Hurst datasets and results were not overwritten.

## 9. Combined Forecasting Results

| Model | RMSE | MAE | RMSE change |
|---|---:|---:|---:|
| Conventional | 0.014593 | 0.008342 | 0.00% |
| All Hurst | 0.014934 | 0.008455 | +2.34% |
| Signed Hurst | 0.015197 | 0.008528 | +4.14% |
| Absolute Hurst | 0.014529 | 0.008591 | -0.44% |
| All PE | 0.015275 | 0.009107 | +4.67% |
| Signed PE | 0.015136 | 0.008604 | +3.72% |
| Absolute PE | 0.014622 | 0.008409 | +0.20% |
| All Physics | 0.015355 | 0.008956 | +5.22% |
| Absolute Physics | 0.014384 | 0.008490 | -1.43% |

The absolute physics configuration combines two absolute
Hurst features and four absolute permutation entropy
features with the eight conventional predictors.

It achieved the lowest pooled RMSE but increased
MAE by 1.77%.

Its RMSE was lower than the conventional model in
three of the four outer folds.

## 10. Statistical Evaluation

Paired Diebold-Mariano tests used Bartlett HAC variance
estimation with lag lengths 4, 10, 20 and 40.

For the combined absolute physics model:

| HAC lag | MSE DM statistic | p-value |
|---:|---:|---:|
| 4 | -1.3218 | 0.1862 |
| 10 | -1.3023 | 0.1928 |
| 20 | -1.3609 | 0.1735 |
| 40 | -1.5203 | 0.1284 |

Paired within-fold moving-block bootstrap experiments
used 5000 repetitions per block length.

| Block length | Lower 95% CI | Upper 95% CI |
|---:|---:|---:|
| 5 | -4.634% | +0.902% |
| 20 | -5.352% | +1.164% |
| 60 | -4.483% | +0.433% |

All confidence intervals include zero.

The observed forecasting improvement is therefore
statistically inconclusive at the 5% level.

These tests are exploratory and do not fully account
for development-stage model selection or multiplicity.

## 11. Forecast Error Distribution

The combined absolute physics model exhibited:

| Absolute error quantile | Change |
|---|---:|
| Median | +8.93% |
| 90th percentile | -2.03% |
| 95th percentile | -2.31% |
| 99th percentile | -0.20% |
| Maximum | -0.82% |

This suggests a potential trade-off between typical
forecast accuracy and larger forecasting errors.

## 12. Conclusions

Permutation entropy captures ordinal properties of
financial returns that differ from the scaling and
persistence properties measured by DFA Hurst.

Permutation entropy alone did not improve pooled Ridge
forecasting performance.

Combining absolute-return Hurst and entropy features
produced a modest 1.43% development RMSE improvement,
with reductions in several upper-tail error quantiles.

However, statistical superiority was not established.

Absolute-return physics features will be retained as
candidates for subsequent diffusion scaling and
nonlinear machine-learning experiments.

## 13. Limitations

- Finite-sample entropy estimation bias.
- Saturation near maximum normalized entropy.
- Substantial overlap between rolling windows.
- Overlapping five-day volatility targets.
- Potential feature redundancy.
- Exploratory market regime comparisons.
- Model selection and repeated development evaluation.
- Dependence and nonstationarity across scoring folds.
- No independent PE holdout evaluation.
- QLIKE evaluation remains pending for PE experiments.
- Current forecasting experiments are limited to Ridge.

The original holdout was previously evaluated for Hurst.
It remains excluded from permutation entropy development
but is not a completely pristine project-wide holdout.

## 14. Next Stage

Implement diffusion scaling and validate the estimator
on synthetic normal and anomalous diffusion processes.

Then investigate whether diffusion-related features
provide complementary information alongside memory
and ordinal complexity.


# Rolling Diffusion Scaling and Combined Physics Forecasting

## 1. Objective

Investigate displacement scaling in financial markets
using mean squared displacement (MSD), and determine
whether diffusion-related features provide complementary
information for five-day realized volatility forecasting.

The study extends the previous DFA Hurst and permutation
entropy investigations.

## 2. Physical Foundation

Financial displacement is defined using logarithmic
prices. Daily log returns represent increments of the
log-price trajectory.

The diffusion scaling exponent is estimated from:

    MSD(tau) = C * tau^alpha

Normal diffusion corresponds to alpha = 1.

Subdiffusive and superdiffusive scaling correspond to
alpha below and above one, respectively.

Two estimators were implemented:

- Raw MSD, including systematic displacement.
- Centered MSD, removing mean displacement at each scale.

For ideal fractional Brownian motion, alpha = 2H.
This relationship is not assumed to hold universally
for financial time series.

## 3. Synthetic Validation

Synthetic experiments included:

- Brownian motion
- Ballistic motion
- Fractional Gaussian noise
- Brownian motion with constant drift
- Finite-sample bias analysis
- Fitting-scale sensitivity
- Direct displacement calculations
- Amplitude invariance
- Centered drift invariance
- Invalid-input rejection
- Rolling alignment
- Present and future perturbation tests

All mathematical and causal checks passed.

Fractional Gaussian noise was generated exclusively for
synthetic estimator validation, not financial modelling.

Using 2048 increments and 200 realizations:

| H | Expected alpha | Raw alpha | Centered alpha |
|---:|---:|---:|---:|
| 0.25 | 0.50 | 0.500039 | 0.499411 |
| 0.35 | 0.70 | 0.702177 | 0.700518 |
| 0.50 | 1.00 | 0.995125 | 0.989647 |
| 0.65 | 1.30 | 1.297349 | 1.280934 |
| 0.75 | 1.50 | 1.486705 | 1.454371 |

Centered MSD exhibits increasing downward estimation
bias for persistent synthetic processes.

## 4. Drift Sensitivity

For Brownian increments with constant drift:

    MSD(tau) = sigma^2 * tau + mu^2 * tau^2

Increasing drift produces apparent superdiffusive
scaling in the raw estimator.

| Drift | Raw alpha | Centered alpha |
|---:|---:|---:|
| 0.00 | 0.996212 | 0.993769 |
| 0.10 | 1.087767 | 0.993769 |
| 0.25 | 1.350231 | 0.993769 |
| 0.50 | 1.649422 | 0.993769 |
| 1.00 | 1.868626 | 0.993769 |

The centered estimator is invariant to constant drift.

However, finite-sample centering introduces additional
downward bias, particularly for persistent processes.

## 5. Finite-Sample Analysis and Parameter Selection

Monte Carlo experiments evaluated windows of
63, 126, 252, 504 and 1008 observations.

Three displacement scale grids were investigated:

- Short: 1, 2, 4, 8, 16
- Medium: 2, 4, 8, 16, 32
- Long: 4, 8, 16, 32, 64

The short grid achieved the lowest estimation RMSE
in all tested matched scale-selection configurations.

For normal diffusion using a 504-observation window:

| Grid | Raw RMSE | Centered RMSE |
|---|---:|---:|
| Short | 0.066618 | 0.068538 |
| Medium | 0.098902 | 0.102070 |
| Long | 0.152947 | 0.166137 |

The financial study therefore retained:

- Windows: 252 and 504 trading days
- Scales: 1, 2, 4, 8 and 16 trading days
- Raw and centered MSD
- Strictly past-only features with lag 1

Parameter selection was based on synthetic experiments,
not financial forecasting performance.

## 6. Financial Feature Generation

Four rolling diffusion features were generated:

- diff_raw_252
- diff_centered_252
- diff_raw_504
- diff_centered_504

Signed log returns were used because their cumulative
sum reconstructs logarithmic price displacement.

Original split labels and target values were preserved.

Development dataset:

- Total observations: 2990
- Training: 2429
- Validation: 556
- Purged: 5
- Test: 0

Matched complete observations:

- Training: 1946
- Validation: 556
- Total: 2502
- First complete date: 2013-04-08
- Last development date: 2023-03-21

The combined physics dataset contains 28 columns,
including 24 candidate predictors:

- 8 conventional financial features
- 4 DFA Hurst features
- 8 permutation entropy features
- 4 diffusion features

All physics features follow a past-only convention.

## 7. Financial Diffusion Characteristics

Training-only results:

| Feature | Market mean | Brownian mean | Difference |
|---|---:|---:|---:|
| Raw 252 | 0.926768 | 0.998749 | -0.071981 |
| Centered 252 | 0.886858 | 0.977413 | -0.090555 |
| Raw 504 | 0.913307 | 0.995060 | -0.081753 |
| Centered 504 | 0.887810 | 0.982716 | -0.094906 |

Market diffusion exponents were descriptively below
finite-sample Brownian benchmarks.

For the centered 504-day estimator, 34.69% of rolling
windows fell below the Brownian fifth percentile.

For the raw 504-day estimator, the corresponding
proportion was 23.90%.

These findings suggest apparent subdiffusive scaling
over the selected 1-16 trading-day horizons.

Overlapping windows prevent direct interpretation
as formal independent hypothesis tests.

Mean log-log regression R-squared values exceeded
0.99 for all four configurations.

High R-squared does not independently establish
a genuine or universal diffusion power law.

## 8. Relationship Between Diffusion and DFA Hurst

For ideal fractional Brownian motion, alpha = 2H.

Observed training results:

| Window | MSD | Mean alpha | Mean 2H | Pearson |
|---:|---|---:|---:|---:|
| 252 | Raw | 0.926768 | 0.939810 | 0.688661 |
| 252 | Centered | 0.886858 | 0.939810 | 0.682199 |
| 504 | Raw | 0.913307 | 0.896829 | 0.522703 |
| 504 | Centered | 0.887810 | 0.896829 | 0.638993 |

The estimators exhibit moderate to strong association,
but are not numerically interchangeable.

Possible explanations include differing fitting scales,
finite-sample bias, drift and nonstationarity.

Their association suggests potential feature redundancy,
but does not establish that they contain identical
forecasting information.

## 9. COVID-19 Case Study

For the 252-day window:

| Period | Raw alpha | Centered alpha | Mean 2H |
|---|---:|---:|---:|
| Pre-COVID | 0.957416 | 0.947231 | 0.987320 |
| COVID shock | 0.939636 | 0.923892 | 0.869597 |
| Post-shock | 0.986873 | 0.984515 | 1.132042 |

The diffusion and DFA estimators responded differently
during the post-shock period.

Long rolling windows and descriptive regime boundaries
limit causal interpretation.

## 10. Forecasting Methodology

The previous Ridge evaluation engine was reused with:

- Four expanding chronological outer folds
- 252 scoring observations per fold
- Five-observation gaps
- Nested chronological regularization selection
- Training-only feature standardization
- Identical matched observations across configurations

Each model generated 1008 development forecasts.

Previous conventional, all-PE and absolute-physics
predictions were successfully reproduced.

No original test observations were included in
diffusion feature development or evaluation.

## 11. Forecasting Results

| Model | RMSE | MAE | RMSE change |
|---|---:|---:|---:|
| E0 Conventional | 0.014593 | 0.008342 | 0.00% |
| E2 All PE | 0.015275 | 0.009107 | +4.67% |
| E3 Absolute Physics | 0.014384 | 0.008490 | -1.43% |
| E4 All Diffusion | 0.014786 | 0.008375 | +1.32% |
| E4 Raw Diffusion | 0.014541 | 0.008374 | -0.36% |
| E4 Centered Diffusion | 0.014620 | 0.008347 | +0.18% |
| E5 All Physics | 0.015666 | 0.009461 | +7.35% |
| E5 Absolute + Diffusion | 0.014775 | 0.008937 | +1.25% |
| E5 Absolute + Raw | 0.014437 | 0.008610 | -1.07% |
| E5 Absolute + Centered | 0.014464 | 0.008446 | -0.89% |

The previous E3 absolute Hurst and permutation entropy
configuration retained the lowest pooled RMSE.

The conventional model retained the lowest pooled MAE.

Raw diffusion alone achieved a modest RMSE improvement,
but no diffusion addition improved the RMSE of E3.

## 12. Statistical Evaluation

Paired Diebold-Mariano tests employed Bartlett HAC
variance estimation with lags 4, 10, 20 and 40.

Paired within-fold moving-block bootstrap experiments
used block lengths 5, 20 and 60 and 5000 repetitions
per comparison.

### Raw Diffusion vs Conventional

- RMSE change: -0.3574%
- MAE change: +0.3789%
- DM MSE p-values: 0.1578 to 0.1991

RMSE confidence intervals:

| Block | Lower | Upper |
|---:|---:|---:|
| 5 | -1.070% | +0.140% |
| 20 | -1.319% | +0.084% |
| 60 | -1.255% | -0.082% |

Only the 60-day interval excludes zero.

The observed improvement is therefore weak and
sensitive to the statistical configuration.

### Incremental Diffusion vs E3

| Addition | RMSE change | MAE change |
|---|---:|---:|
| Raw | +0.3718% | +1.4150% |
| Centered | +0.5549% | -0.5110% |
| All diffusion | +2.7232% | +5.2659% |

For E3 plus all diffusion features:

| HAC lag | MSE p-value | MAE p-value |
|---:|---:|---:|
| 4 | 0.0004 | 0.0005 |
| 10 | 0.0020 | 0.0036 |
| 20 | 0.0041 | 0.0122 |
| 40 | 0.0051 | 0.0337 |

RMSE bootstrap confidence intervals:

| Block | Lower | Upper |
|---:|---:|---:|
| 5 | +1.388% | +6.121% |
| 20 | +1.210% | +7.630% |
| 60 | +1.770% | +7.570% |

The results consistently indicate deterioration
when all diffusion features are added to E3.

All statistical comparisons remain exploratory,
given repeated development evaluation, model
selection and unadjusted multiple comparisons.

## 13. Conclusions

Diffusion scaling captures interpretable physical
properties of financial displacement.

The observed market exponents exhibit descriptive
departures from finite-sample Brownian benchmarks.

Diffusion and DFA Hurst are related but imperfectly
correlated scaling estimators.

Raw diffusion alone produced a small development
RMSE improvement that was not statistically robust.

Adding all diffusion features to the previous
best physics configuration worsened performance.

Selective combinations of physics features were
more effective than indiscriminately adding all
available physics predictors in Ridge regression.

## 14. Limitations

- Finite-sample exponent estimation bias.
- Centering-induced downward bias.
- Overlapping displacement intervals.
- Overlapping rolling windows and forecast targets.
- Limited displacement scale range.
- Different fitting scales for MSD and DFA.
- Market nonstationarity.
- Feature redundancy.
- Repeated development-stage model selection.
- Unadjusted multiple statistical comparisons.
- Ridge-only forecasting experiments.
- QLIKE evaluation remains pending.
- No independent diffusion holdout evaluation.

The original test period was previously evaluated
during the Hurst study and is not a completely
pristine project-wide holdout.

## 15. Next Stage

Retain all validated physics features in the
master dataset.

Evaluate nonlinear machine-learning models using
matched chronological folds and controlled
feature-group ablations.

Investigate XGBoost, neural networks, explainability,
feature importance and financial risk forecasting.

Select configurations using development data only.

The original test period must not be used for
feature selection or hyperparameter optimization.

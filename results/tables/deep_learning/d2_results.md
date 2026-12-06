# D2 physics-enhanced MLP results

This development-only experiment isolates feature augmentation using the D1 model family and two training policies. Tuned augmentation repeats the same search per feature set. Controlled augmentation uses each D1 fold's settings and each seed's selected epoch budget. Input dimension changes parameter count and initialization geometry. The controlled comparison therefore does not identify a causal effect at fixed parameter count.

## Matched scores

The following differences use full-precision M1 as the reference. Lower is better for all three losses.

| phase | model | rmse | mae | qlike | rmse_pct | mae_pct | qlike_pct | negative_count | qlike_floor_count |
|---|---|---|---|---|---|---|---|---|---|
| tuned | M1 | 0.0163402 | 0.00912695 | 0.653591 | 0 | 0 | 0 | 0 | 0 |
| controlled | M1 | 0.0163402 | 0.00912695 | 0.653591 | 0 | 0 | 0 | 0 | 0 |
| tuned | M2 | 0.0195097 | 0.0127783 | 0.833158 | 19.3972 | 40.0068 | 27.4739 | 0 | 0 |
| controlled | M2 | 0.0166382 | 0.0109015 | 0.673859 | 1.82414 | 19.4425 | 3.10111 | 0 | 0 |
| tuned | M3 | 0.0206251 | 0.0137858 | 0.709345 | 26.2234 | 51.0448 | 8.5304 | 0 | 0 |
| controlled | M3 | 0.019971 | 0.0131497 | 0.61079 | 22.2204 | 44.0753 | -6.54859 | 0 | 0 |
| tuned | M4 | 0.019428 | 0.0130382 | 0.759727 | 18.8972 | 42.8538 | 16.2389 | 0 | 0 |
| controlled | M4 | 0.0238714 | 0.0160477 | 0.823261 | 46.0903 | 75.8274 | 25.9596 | 0 | 0 |
| tuned | M5 | 0.0185319 | 0.0121016 | 0.804453 | 13.4132 | 32.5923 | 23.0821 | 0 | 0 |
| controlled | M5 | 0.021941 | 0.0146339 | 0.890792 | 34.2762 | 60.3375 | 36.2919 | 0 | 0 |
| tuned | M6 | 0.0165351 | 0.00948883 | 0.737746 | 1.193 | 3.965 | 12.8758 | 0 | 0 |
| controlled | M6 | 0.0154932 | 0.00904378 | 0.734519 | -5.18323 | -0.911187 | 12.3821 | 0 | 0 |
| tuned | M7 | 0.0172191 | 0.0097957 | 0.675779 | 5.37875 | 7.32719 | 3.39487 | 0 | 0 |
| controlled | M7 | 0.0170156 | 0.00966727 | 0.603239 | 4.13378 | 5.92005 | -7.70396 | 0 | 0 |
| tuned | M8 | 0.0195811 | 0.01382 | 0.69172 | 19.8339 | 51.4202 | 5.83385 | 0 | 0 |
| controlled | M8 | 0.0244022 | 0.0168532 | 0.687971 | 49.3389 | 84.6535 | 5.26025 | 0 | 0 |
| tuned | M9 | 0.0201112 | 0.0141012 | 0.632441 | 23.0782 | 54.5005 | -3.23597 | 0 | 0 |
| controlled | M9 | 0.0208481 | 0.0150302 | 0.61641 | 27.5881 | 64.6789 | -5.68869 | 0 | 0 |
| tuned | M10 | 0.0267581 | 0.0184739 | 0.741789 | 63.7562 | 102.41 | 13.4943 | 0 | 0 |
| controlled | M10 | 0.023686 | 0.0154903 | 0.595752 | 44.9558 | 69.72 | -8.84944 | 0 | 0 |

- Tuned RMSE improved for none. MAE improved for none. QLIKE improved for M9.
- Controlled RMSE improved for M6. MAE improved for M6. QLIKE improved for M3, M7, M9, M10.
- Absolute Hurst M3 changed tuned RMSE by +26.223% and controlled RMSE by +22.220%.
- All-feature M10 changed tuned RMSE by +63.756% and controlled RMSE by +44.956%.
- The best tuned combined feature set M8–M10 was M8 by RMSE. The best tuned single-group augmentation M2–M7 was M6.
- Feature sets below each family’s own conventional RMSE are MLP (none), Ridge (M3, M7, M8, M9), XGBoost (M3). The side-by-side 30-row table gives the exact cross-family comparisons. These findings are descriptive.
- The M4/M5 rows isolate permutation entropy augmentations and the M6/M7 rows isolate diffusion augmentations. Their differences against M1 measure the combined influence of added predictors and the specified training policy.

## Initialization and convergence

| model | rmse_mean | rmse_std | rmse_range | rmse_ensemble_vs_seed_mean_pct |
|---|---|---|---|---|
| M1 | 0.0166019 | 0.000968269 | 0.0024983 | -1.57643 |
| M10 | 0.0290657 | 0.00702392 | 0.0160702 | -7.93947 |
| M2 | 0.0201389 | 0.00175742 | 0.00418877 | -3.12442 |
| M3 | 0.0209812 | 0.00253425 | 0.0062014 | -1.69704 |
| M4 | 0.0208658 | 0.0034792 | 0.00833536 | -6.89063 |
| M5 | 0.0246281 | 0.00792108 | 0.0193498 | -24.7528 |
| M6 | 0.0167999 | 0.00109782 | 0.00288461 | -1.57612 |
| M7 | 0.0175274 | 0.00185425 | 0.00492766 | -1.75889 |
| M8 | 0.0214095 | 0.00121648 | 0.00278552 | -8.54006 |
| M9 | 0.0210393 | 0.00230185 | 0.00626405 | -4.41121 |

| model | sum | size |
|---|---|---|
| M10 | 316 | 320 |
| M2 | 303 | 320 |
| M3 | 297 | 320 |
| M4 | 312 | 320 |
| M5 | 313 | 320 |
| M6 | 311 | 320 |
| M7 | 307 | 320 |
| M8 | 303 | 320 |
| M9 | 309 | 320 |

M1 had 292 late-overfitting trials out of 320. D2 used the same definition, requiring lower terminal training loss and higher terminal validation RMSE relative to the winning epoch. Seed dispersion measures sensitivity to initialization and training randomness. It does not supply a calibrated prediction interval.

Ensemble forecasts required no flooring. The affected individual networks are below. QLIKE can become very large when a negative forecast is floored. RMSE and MAE use raw outputs.

| phase | model | seed | negative_count | qlike_floor_count | qlike |
|---|---|---|---|---|---|
| tuned | M5 | 31415 | 218 | 218 | 2.23987e+08 |
| tuned | M8 | 123 | 1 | 1 | 194356 |

| model | regime | n | mean_sd | p95_sd |
|---|---|---|---|---|
| M1 | all | 1008 | 0.00205157 | 0.00487486 |
| M1 | extreme | 140 | 0.0050073 | 0.0174856 |
| M2 | all | 1008 | 0.00459501 | 0.0094325 |
| M2 | extreme | 140 | 0.00698793 | 0.0233361 |
| M3 | all | 1008 | 0.00378466 | 0.00856631 |
| M3 | extreme | 140 | 0.00673016 | 0.0190228 |
| M4 | all | 1008 | 0.00629766 | 0.0226793 |
| M4 | extreme | 140 | 0.00934684 | 0.0243378 |
| M5 | all | 1008 | 0.0116542 | 0.0506842 |
| M5 | extreme | 140 | 0.0175462 | 0.0531515 |
| M6 | all | 1008 | 0.00256391 | 0.0057706 |
| M6 | extreme | 140 | 0.00489666 | 0.0146467 |
| M7 | all | 1008 | 0.00269239 | 0.00643844 |
| M7 | extreme | 140 | 0.00590166 | 0.0193558 |
| M8 | all | 1008 | 0.00768999 | 0.0207822 |
| M8 | extreme | 140 | 0.00986933 | 0.0229456 |
| M9 | all | 1008 | 0.00615787 | 0.01438 |
| M9 | extreme | 140 | 0.00822037 | 0.0165993 |
| M10 | all | 1008 | 0.0111323 | 0.0279189 |
| M10 | extreme | 140 | 0.0174745 | 0.0305003 |

The selected-settings file gives all 72 policy, feature-set and fold records with the exact seed-specific epoch counts.

## Retrospective extreme volatility

| model | n | rmse | mae | qlike |
|---|---|---|---|---|
| M1 | 140 | 0.0391275 | 0.0293719 | 2.55983 |
| M2 | 140 | 0.0389567 | 0.0289013 | 1.72671 |
| M3 | 140 | 0.0399636 | 0.0298822 | 1.33422 |
| M4 | 140 | 0.0359357 | 0.0263659 | 2.46973 |
| M5 | 140 | 0.0365112 | 0.0259667 | 2.74621 |
| M6 | 140 | 0.0389886 | 0.0284021 | 2.72489 |
| M7 | 140 | 0.0408572 | 0.030861 | 2.3678 |
| M8 | 140 | 0.0352297 | 0.023411 | 1.53397 |
| M9 | 140 | 0.0352806 | 0.0235338 | 1.41372 |
| M10 | 140 | 0.0418358 | 0.0312689 | 1.34639 |

Among the 140 extreme origins, RMSE improved for M2, M4, M5, M6, M8, M9. MAE improved for M2, M4, M5, M6, M8, M9. QLIKE improved for M2, M3, M4, M7, M8, M9, M10. The cutoff came from each outer training window, and classifying scoring origins uses their subsequently realized targets. The common high, medium and low regimes instead use lagged realized volatility. The separate tail table covers severe underprediction and upper absolute-error quantiles.

## Paired inference

The nine prespecified contrasts yielded 108 DM tests and 81 paired moving-block percentile intervals. There were 42 Holm-adjusted p-values below 0.05. The minimum raw p-value was 1.09798e-17. The smallest adjusted p-value was 1.18581e-15. Bootstrap intervals are pointwise and conditional on fitted forecasts. HAC uses actual session positions and blocks never cross scoring-fold or session gaps. The controlled results use descriptive comparisons.

Of the Holm-significant tests, 42 favored M1 and 0 favored the augmentation. The number of pointwise intervals entirely below zero was 0.

## Audit and scope

Completed 2,880 inner fits, 576 candidate-fold evaluations, 36 tuned winners and 360 outer fits. Logged inner fit time summed to 5761.5 seconds. Tuned outer fits summed to 182.5 seconds and controlled outer fits to 396.1 seconds. These are sums of fit timers. Checkpointing, evaluation and audit replays add wall time.

The archive audit independently recalculated every validation ensemble and selection rank, checked epoch inheritance and independently calculated preprocessing statistics. Reloading all 360 outer checkpoints reproduced forecasts exactly. A separate CPU process refitted all nine fold-1 tuned inner winners and tuned and controlled outer models for seed 42. The other fit records were verified from stored predictions, histories and weights. The audit did not retrain losing candidates. Independent calculations checked metric formulas, Bartlett kernels, Holm adjustment and paired resamples.

D0–D1 and previous Ridge and XGBoost artifacts retain their approved content. The approved development snapshot ended on 21 March 2023. The last five targets retain their documented provenance limit. Zero original test observations were accessed. This is exploratory and does not establish causal mechanisms or trading performance. Results should inform the LSTM phase through the frozen feature sets, matched sample and comparison budgets. Differences found here do not establish which sequence inputs will work best.

See the CSVs and figures in this directory, the frozen protocol, [the audit](d2_audit.md) and [the D2 runbook](../../../docs/d2_methodology.md).

# D5-B physics-guided development forecasts

All rows use the original 1,008 matched scoring origins in four folds. Negative P4-minus-comparator differences favor P4. P0 is the archived MLP, P1 the positive MLP, P2 the structural baseline, P3 the free hybrid, P4 the regularized hybrid and P5 the generically regularized positive MLP.

## Pooled scores

| group | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|
| P0 | 0.01634018 | 0.009126948 | 0.6535909 | 0 | 0 |
| P1 | 0.01487221 | 0.008395426 | 0.6169491 | 0 | 0 |
| P2 | 0.01605501 | 0.009856425 | 0.5410605 | 0 | 0 |
| P3 | 0.01647702 | 0.0091329 | 0.6647796 | 0 | 0 |
| P4 | 0.01661038 | 0.009065057 | 0.6447541 | 0 | 0 |
| P5 | 0.01486854 | 0.008390623 | 0.6164309 | 0 | 0 |

P4 percentage changes relative to each group

| group | rmse | mae | qlike |
|---|---|---|---|
| P0 | 1.653598 | -0.6781155 | -1.352041 |
| P1 | 11.6874 | 7.976145 | 4.506849 |
| P2 | 3.459171 | -8.028958 | 19.16488 |
| P3 | 0.8093552 | -0.742839 | -3.012354 |
| P4 | 0 | 0 | 0 |
| P5 | 11.71493 | 8.037946 | 4.594698 |

## Fold scores

| group | fold | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|
| P0 | 1 | 0.02162929 | 0.009311332 | 0.7993915 | 0 | 0 |
| P0 | 2 | 0.01979191 | 0.01210466 | 0.9786092 | 0 | 0 |
| P0 | 3 | 0.006985844 | 0.005440464 | 0.4112379 | 0 | 0 |
| P0 | 4 | 0.01263558 | 0.009651338 | 0.425125 | 0 | 0 |
| P1 | 1 | 0.0212288 | 0.009219729 | 0.7837647 | 0 | 0 |
| P1 | 2 | 0.01562156 | 0.009677713 | 0.9292897 | 0 | 0 |
| P1 | 3 | 0.0069315 | 0.005490427 | 0.3743864 | 0 | 0 |
| P1 | 4 | 0.01191592 | 0.009193833 | 0.3803557 | 0 | 0 |
| P2 | 1 | 0.02123258 | 0.0106739 | 0.7278269 | 0 | 0 |
| P2 | 2 | 0.01882613 | 0.01257951 | 0.6893276 | 0 | 0 |
| P2 | 3 | 0.008167653 | 0.006745878 | 0.3975838 | 0 | 0 |
| P2 | 4 | 0.01261337 | 0.009426411 | 0.3495036 | 0 | 0 |
| P3 | 1 | 0.02306504 | 0.009575552 | 0.8923411 | 0 | 0 |
| P3 | 2 | 0.01829851 | 0.01085553 | 0.9379975 | 0 | 0 |
| P3 | 3 | 0.007803668 | 0.006398692 | 0.3869012 | 0 | 0 |
| P3 | 4 | 0.01257936 | 0.009701825 | 0.4418786 | 0 | 0 |
| P4 | 1 | 0.0230686 | 0.009577567 | 0.891981 | 0 | 0 |
| P4 | 2 | 0.01887327 | 0.0107399 | 0.8947292 | 0 | 0 |
| P4 | 3 | 0.007815247 | 0.006412187 | 0.3870523 | 0 | 0 |
| P4 | 4 | 0.01241693 | 0.009530569 | 0.4052538 | 0 | 0 |
| P5 | 1 | 0.02122861 | 0.00921967 | 0.7838922 | 0 | 0 |
| P5 | 2 | 0.01561243 | 0.009671798 | 0.9276149 | 0 | 0 |
| P5 | 3 | 0.006919369 | 0.005477542 | 0.3738269 | 0 | 0 |
| P5 | 4 | 0.01191698 | 0.009193482 | 0.3803897 | 0 | 0 |

## Historical descriptive comparisons

| model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|
| Ridge | 0.01459275 | 0.008341934 | 0.8399417 | 0 | 0 |
| XGBoost tuned | 0.016437 | 0.008622311 | 0.7492625 | 0 | 0 |
| Conventional MLP | 0.01634018 | 0.009126948 | 0.6535909 | 0 | 0 |
| Conventional LSTM D3 | 0.01740704 | 0.008965089 | 0.8568213 | 0 | 0 |
| Rematched LSTM D4 | 0.01848144 | 0.009339459 | 1.094248 | 0 | 0 |

D4 rematched LSTM training partitions had 19 fewer origins. P0 used a different search. Differences against these archives cannot isolate positivity or architecture effects.

## Selected configurations

| fold | group | strength | epochs | rmse |
|---|---|---|---|---|
| 1 | P1 | 0 | [42, 50, 40, 45, 55] | 0.008480701 |
| 1 | P3 | 0 | [80, 54, 60, 109, 55] | 0.008527866 |
| 1 | P4 | 0.001 | [80, 54, 60, 109, 55] | 0.00852954 |
| 1 | P5 | 0.001 | [42, 50, 40, 45, 55] | 0.00848067 |
| 2 | P1 | 0 | [12, 12, 10, 8, 8] | 0.01307137 |
| 2 | P3 | 0 | [12, 12, 31, 8, 18] | 0.01317669 |
| 2 | P4 | 0.1 | [12, 12, 31, 8, 32] | 0.01317245 |
| 2 | P5 | 0.01 | [12, 12, 10, 8, 8] | 0.01307107 |
| 3 | P1 | 0 | [7, 12, 8, 9, 8] | 0.02007903 |
| 3 | P3 | 0 | [1, 1, 1, 1, 6] | 0.02102694 |
| 3 | P4 | 0.1 | [1, 1, 1, 1, 6] | 0.02102064 |
| 3 | P5 | 0.001 | [7, 19, 8, 9, 8] | 0.02008889 |
| 4 | P1 | 0 | [8, 104, 8, 10, 15] | 0.006874563 |
| 4 | P3 | 0 | [47, 161, 62, 76, 17] | 0.006920297 |
| 4 | P4 | 0.1 | [114, 155, 53, 76, 30] | 0.006887308 |
| 4 | P5 | 0.001 | [8, 104, 8, 10, 15] | 0.006875068 |

Epoch order follows seeds 42, 123, 2026, 31415 and 27182. All 32 candidate-fold validation scores, including losing strengths, are in [rankings](d5_rankings.csv).

## Inference

5 of 48 primary DM tests passed one Holm adjustment. Smallest adjusted p = 2.86922e-07.

| group | loss | lag | mean_difference | statistic | p | p_holm |
|---|---|---|---|---|---|---|
| P3 | QLIKE | 4 | -0.02002551 | -5.817385 | 5.977532e-09 | 2.869215e-07 |
| P3 | QLIKE | 10 | -0.02002551 | -5.339495 | 9.320599e-08 | 4.380681e-06 |
| P3 | QLIKE | 20 | -0.02002551 | -4.751961 | 2.014528e-06 | 9.266827e-05 |
| P3 | QLIKE | 40 | -0.02002551 | -4.08913 | 4.329948e-05 | 0.001948477 |
| P2 | AE | 40 | -0.0007913683 | -3.420964 | 0.000623995 | 0.02745578 |

Counts of pointwise 95% paired bootstrap intervals excluding zero, conditional on fitted forecasts:

| group | favors_P4 | favors_reference |
|---|---|---|
| P1 | 0 | 6 |
| P2 | 3 | 2 |
| P3 | 6 | 0 |
| P5 | 0 | 6 |

[All DM tests](d5_dm.csv) · [All intervals](d5_bootstrap.csv)

## Structural decomposition

| fold | partition | scale | intercept_daily | daily_weight | weekly_weight | monthly_weight | scaled_variance_sse | max_complementarity |
|---|---|---|---|---|---|---|---|---|
| 1 | inner | 0.01482893 | 3.075106e-05 | 0.117918 | 0.2249198 | 0.1552266 | 4159.876 | 1.362424e-13 |
| 1 | outer | 0.01559466 | 3.160354e-05 | 0.06859291 | 0.2831434 | 0.1824399 | 5008.237 | 3.160656e-13 |
| 2 | inner | 0.01559371 | 3.15534e-05 | 0.06862444 | 0.2831361 | 0.1827141 | 5008.559 | 4.879869e-14 |
| 2 | outer | 0.01601836 | 9.896326e-06 | 0.1229059 | 0.833114 | 0 | 13304.78 | 3.353467e-13 |
| 3 | inner | 0.01575019 | 3.155148e-05 | 0.1086017 | 0.35162 | 0.1146562 | 6956.77 | 5.196694e-13 |
| 3 | outer | 0.0181437 | 4.330659e-05 | 0.1552568 | 0.4621125 | 0.02014704 | 53544.42 | 3.065086e-12 |
| 4 | inner | 0.01814954 | 4.349446e-05 | 0.1551842 | 0.4622758 | 0.0200504 | 53467.76 | 1.856658e-12 |
| 4 | outer | 0.01818685 | 4.211298e-05 | 0.1536917 | 0.4631611 | 0.02137152 | 53288.91 | 9.991861e-12 |

The intercept is daily squared-return variance. Multiply it by five for its horizon contribution. The other coefficients multiply the daily, five-session or 22-session daily-scale proxy, respectively, before multiplication by five. The contributions below are additive in variance space. The square root yields the P2 forecast.

| fold | regime | component | n | mean_variance | mean_origin_share |
|---|---|---|---|---|---|
| 1 | all | intercept | 252 | 0.0001580177 | 0.5533214 |
| 1 | all | daily | 252 | 6.123499e-05 | 0.05560534 |
| 1 | all | weekly | 252 | 0.0001879036 | 0.2331243 |
| 1 | all | monthly | 252 | 7.450615e-05 | 0.157949 |
| 2 | all | intercept | 252 | 4.948163e-05 | 0.1228294 |
| 2 | all | daily | 252 | 0.0002255804 | 0.09654562 |
| 2 | all | weekly | 252 | 0.00172294 | 0.780625 |
| 2 | all | monthly | 252 | 0 | 0 |
| 3 | all | intercept | 252 | 0.0002165329 | 0.5497044 |
| 3 | all | daily | 252 | 6.765323e-05 | 0.09939333 |
| 3 | all | weekly | 252 | 0.000198185 | 0.3341728 |
| 3 | all | monthly | 252 | 8.163902e-06 | 0.01672953 |
| 4 | all | intercept | 252 | 0.0002105649 | 0.3057767 |
| 4 | all | daily | 252 | 0.0001651636 | 0.1428712 |
| 4 | all | weekly | 252 | 0.0004995111 | 0.520775 |
| 4 | all | monthly | 252 | 2.35035e-05 | 0.03057714 |

[All regime-specific contributions](d5_contributions.csv)

## Corrections

| group | fold | regime | n_seed_origins | mean_g | mean_abs_g | positive | near_lower | near_upper | min_multiplier | p05 | median | p95 | max_multiplier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P3 | 1 | all | 1260 | -0.2074745 | 0.2571165 | 0.2174603 | 0 | 0 | 0.536781 | 0.6143612 | 0.7735919 | 1.177512 | 1.584342 |
| P4 | 1 | all | 1260 | -0.2070653 | 0.2566572 | 0.2166667 | 0 | 0 | 0.5367091 | 0.6146593 | 0.7738094 | 1.177628 | 1.584007 |
| P3 | 2 | all | 1260 | -0.2241819 | 0.2490526 | 0.1055556 | 0.01746032 | 0 | 0.5002972 | 0.5643622 | 0.8080566 | 1.086985 | 1.474506 |
| P4 | 2 | all | 1260 | -0.2067421 | 0.2401362 | 0.1222222 | 0.01587302 | 0 | 0.5005432 | 0.575531 | 0.8173983 | 1.115109 | 1.788312 |
| P3 | 3 | all | 1260 | -0.05003485 | 0.05004745 | 0.001587302 | 0 | 0 | 0.6965104 | 0.7838936 | 0.9751464 | 0.9860957 | 1.005418 |
| P4 | 3 | all | 1260 | -0.04746667 | 0.04748785 | 0.002380952 | 0 | 0 | 0.7167438 | 0.7996551 | 0.9752594 | 0.9862858 | 1.007959 |
| P3 | 4 | all | 1260 | -0.08509336 | 0.1820951 | 0.4039683 | 0 | 0 | 0.5272936 | 0.6147316 | 0.9556975 | 1.261312 | 1.636069 |
| P4 | 4 | all | 1260 | -0.06762722 | 0.1691022 | 0.4166667 | 0 | 0 | 0.5492075 | 0.6534711 | 0.9610724 | 1.264596 | 1.6247 |

Near-bound fractions use abs(g) ≥ 0.95 log(2) on individual seed forecasts. Positive is the proportion above zero. Multiplier quantiles apply to exp(g). [Regime breakdown](d5_corrections.csv)

## Regimes, tails and seed stability

| group | regime | n | rmse | mae | qlike | qlike_floor_count | negative_count | seed_sd | p95_absolute | p99_under | worst_under | severe_under |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | all | 1008 | 0.01634018 | 0.009126948 | 0.6535909 | 0 | 0 | 0.002051573 | 0.03040551 | 0.05075137 | 0.1435266 | 76 |
| P0 | extreme | 140 | 0.0391275 | 0.02937192 | 2.559833 | 0 | 0 | 0.005007304 | 0.07822173 | 0.129793 | 0.1435266 | 44 |
| P1 | all | 1008 | 0.01487221 | 0.008395426 | 0.6169491 | 0 | 0 | 0.001293502 | 0.02540579 | 0.05058431 | 0.1435726 | 63 |
| P1 | extreme | 140 | 0.03542018 | 0.02564741 | 2.511446 | 0 | 0 | 0.003043091 | 0.07372319 | 0.1221522 | 0.1435726 | 42 |
| P2 | all | 1008 | 0.01605501 | 0.009856425 | 0.5410605 | 0 | 0 | nan | 0.02976632 | 0.05026906 | 0.1289134 | 52 |
| P2 | extreme | 140 | 0.03626987 | 0.02678689 | 1.71471 | 0 | 0 | nan | 0.07181129 | 0.1246848 | 0.1289134 | 47 |
| P3 | all | 1008 | 0.01647702 | 0.0091329 | 0.6647796 | 0 | 0 | 0.001456552 | 0.0269625 | 0.05449642 | 0.1571669 | 78 |
| P3 | extreme | 140 | 0.03950079 | 0.0281497 | 2.6257 | 0 | 0 | 0.00362236 | 0.1015393 | 0.1374328 | 0.1571669 | 53 |
| P4 | all | 1008 | 0.01661038 | 0.009065057 | 0.6447541 | 0 | 0 | 0.001593568 | 0.02660132 | 0.05431879 | 0.1571491 | 76 |
| P4 | extreme | 140 | 0.03995764 | 0.02784892 | 2.549676 | 0 | 0 | 0.004812181 | 0.1015541 | 0.1374111 | 0.1571491 | 53 |
| P5 | all | 1008 | 0.01486854 | 0.008390623 | 0.6164309 | 0 | 0 | 0.001285158 | 0.02541476 | 0.05058313 | 0.1435746 | 63 |
| P5 | extreme | 140 | 0.03541388 | 0.02563779 | 2.509108 | 0 | 0 | 0.003022823 | 0.07370591 | 0.1221464 | 0.1435746 | 42 |

Outer training RV22_past terciles define causal volatility regimes. The retrospective extreme subset exceeds or equals the outer training target 95th percentile. Severe underprediction means forecast below half the realization. Seed SD is the mean within-origin sample SD. [Full regime table](d5_regimes.csv) · [Seed and fold scores](d5_seeds.csv)

## Convergence

| group | median_best | median_terminal | late_flags | fits |
|---|---|---|---|---|
| P1 | 11 | 31 | 20 | 20 |
| P3 | 24.5 | 44.5 | 20 | 20 |
| P4 | 31 | 51 | 60 | 60 |
| P5 | 12 | 32 | 60 | 60 |

Late flags require lower final training MSE and higher final validation RMSE than at the retained checkpoint. [All fits](d5_trials.csv)

## Limits of interpretation

Nonnegative output ensures positivity. Ordinary weight regularization penalizes parameters; structural regularization penalizes the log correction relative to P2. Equal nominal strengths have different scales. P2 minimizes a variance-space objective. A learned correction can compensate for the square-root expectation mismatch as well as nonlinear relationships. The factor-of-two bound is prespecified. Overlapping components and repeated development analysis do not identify causal physical processes or establish architectural novelty. The final five development labels retain their reconstruction limitation.

## Audit

| mode | elapsed_seconds | process_cpu_seconds | peak_MiB |
|---|---|---|---|
| train | 456.2783 | 879.8438 | 409.1484 |
| audit | 23.86822 | 36.34375 | 408.4102 |
| clean | 13.04731 | 13.125 | 409.2812 |

Original fit-loop timers totaled 443.74 elapsed seconds and 868.69 process CPU seconds. Runner elapsed includes setup and verification; CPU can exceed elapsed with two threads.

All eight structural solutions passed independent active-face least-squares and KKT checks. All 240 checksummed records, 32 ensemble rankings, stopping decisions and 80 final model reloads were verified. Training and scoring components recombined to squared baseline forecasts. Separate chronological inputs determine training scaling and immutable coefficients. The 13 prespecified fresh refits matched states, histories, corrections and forecasts, including two in a separate parent checkout using the independently provisioned D3 locked CPU environment. These deterministic replays complement independent metric formulas, dense Bartlett kernels, Holm recalculation and direct paired segmented resampling.

[Diagnostic figures](d5_diagnostics.png) · [Inference and convergence figures](d5_uncertainty.png)

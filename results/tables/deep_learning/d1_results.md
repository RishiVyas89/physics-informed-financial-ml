# D1 conventional MLP results

The development run completed 320 inner fits, 64 ensemble candidate evaluations and 20 outer refits. The five-seed ensemble supplied 1,008 matched forecasts. The separate 36-test D1 family had **0 Holm-adjusted p-values below 0.05**. The minimum adjusted p-value was 0.765241 and the minimum raw p-value was 0.0212567. These development comparisons are exploratory.

## Pooled and fold-level comparisons

| model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|
| Ridge | 0.0145927 | 0.00834193 | 0.839942 | 0 | 0 |
| XGB fixed | 0.0164134 | 0.00863182 | 0.707559 | 0 | 0 |
| XGB tuned | 0.016437 | 0.00862231 | 0.749262 | 0 | 0 |
| MLP | 0.0163402 | 0.00912695 | 0.653591 | 0 | 0 |

- **Ridge** had lower loss on RMSE, MAE. The MLP had lower loss on QLIKE.
- **XGB fixed** had lower loss on MAE. The MLP had lower loss on RMSE, QLIKE.
- **XGB tuned** had lower loss on MAE. The MLP had lower loss on RMSE, QLIKE.

Negative differences favor MLP. The changes below use the archived full-precision comparators.

| reference | metric | difference | percent |
|---|---|---|---|
| Ridge | rmse | 0.00174743 | 11.9747 |
| Ridge | mae | 0.000785014 | 9.41045 |
| Ridge | qlike | -0.186351 | -22.1862 |
| XGB fixed | rmse | -7.32276e-05 | -0.446145 |
| XGB fixed | mae | 0.000495125 | 5.73604 |
| XGB fixed | qlike | -0.0539678 | -7.62732 |
| XGB tuned | rmse | -9.68227e-05 | -0.589053 |
| XGB tuned | mae | 0.000504637 | 5.85269 |
| XGB tuned | qlike | -0.0956716 | -12.7688 |

| fold | model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|
| 1 | Ridge | 0.0212127 | 0.00929556 | 0.76979 | 0 | 0 |
| 1 | XGB fixed | 0.0252436 | 0.0101812 | 1.13635 | 0 | 0 |
| 1 | XGB tuned | 0.0257169 | 0.0103064 | 1.23829 | 0 | 0 |
| 1 | MLP | 0.0216293 | 0.00931133 | 0.799391 | 0 | 0 |
| 2 | Ridge | 0.0145313 | 0.00937383 | 1.75728 | 0 | 0 |
| 2 | XGB fixed | 0.01397 | 0.00903089 | 0.91228 | 0 | 0 |
| 2 | XGB tuned | 0.0141154 | 0.00917443 | 0.964178 | 0 | 0 |
| 2 | MLP | 0.0197919 | 0.0121047 | 0.978609 | 0 | 0 |
| 3 | Ridge | 0.00707421 | 0.00555219 | 0.443795 | 0 | 0 |
| 3 | XGB fixed | 0.0066629 | 0.00513301 | 0.379222 | 0 | 0 |
| 3 | XGB tuned | 0.00676231 | 0.00527774 | 0.379843 | 0 | 0 |
| 3 | MLP | 0.00698584 | 0.00544046 | 0.411238 | 0 | 0 |
| 4 | Ridge | 0.011858 | 0.00914616 | 0.388907 | 0 | 0 |
| 4 | XGB fixed | 0.0141706 | 0.0101822 | 0.402387 | 0 | 0 |
| 4 | XGB tuned | 0.0132048 | 0.00973066 | 0.414735 | 0 | 0 |
| 4 | MLP | 0.0126356 | 0.00965134 | 0.425125 | 0 | 0 |

## Selection and convergence

Epoch counts follow seeds 42, 123, 2026, 31415 and 27182. The chosen configuration varies by fold under the frozen selection rule.

| fold | hidden | candidate | lr | decay | dropout | inner_RMSE | epochs |
|---|---|---|---|---|---|---|---|
| 1 | [32, 16] | 11 | 0.001 | 0.01 | 0 | 0.00848226 | 27, 36, 27, 43, 26 |
| 2 | [32, 16] | 9 | 0.001 | 0.0001 | 0 | 0.0120894 | 6, 5, 3, 4, 3 |
| 3 | [32, 16] | 9 | 0.001 | 0.0001 | 0 | 0.0203412 | 6, 10, 10, 9, 15 |
| 4 | [32, 16] | 13 | 0.0003 | 0.0001 | 0 | 0.00673216 | 114, 159, 131, 161, 16 |

315 of 320 fits stopped before the 200-epoch cap. Median epochs between the best and last checkpoints for selected configurations were fold 1 20, fold 2 20, fold 3 20, fold 4 20. In 292 fits, training loss fell and validation RMSE rose between the selected and terminal checkpoints. This is evidence of within-fold overfitting late in training. Outer errors also reflect regime change and finite-sample variation.

The plotted learning curves use seed 42 of the inner validation winner in each fold. This rule uses the fixed first seed and the inner-selected candidate regardless of outer score.

## Initialization sensitivity

| seed | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|
| 42 | 0.0157562 | 0.00897816 | 0.722061 | 0 | 0 |
| 123 | 0.0162857 | 0.00899538 | 0.659879 | 0 | 0 |
| 2026 | 0.0182545 | 0.00986061 | 0.690288 | 0 | 0 |
| 31415 | 0.0161523 | 0.00908467 | 0.698595 | 0 | 0 |
| 27182 | 0.0165607 | 0.0093289 | 0.657367 | 0 | 0 |

| rmse_mean | rmse_std | rmse_min | rmse_max | mae_mean | mae_std | mae_min | mae_max | qlike_mean | qlike_std | qlike_min | qlike_max | rmse_range | mae_range | qlike_range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0166019 | 0.000968269 | 0.0157562 | 0.0182545 | 0.00924954 | 0.000369164 | 0.00897816 | 0.00986061 | 0.685638 | 0.0272895 | 0.657367 | 0.722061 | 0.0024983 | 0.000882448 | 0.0646933 |

Ensemble RMSE was 1.58% lower than the mean individual RMSE. The ensemble changes relative to typical individual MAE and QLIKE were -1.33% and -4.67%. Materiality can be judged against the observed seed range and the comparator differences. Ensemble variation under repeated draws of five new seeds was outside this design. Seed-level SD measures training randomness conditional on these folds.

| regime | n | mean_sd | p95_sd |
|---|---|---|---|
| low | 129 | 0.000677098 | 0.00134125 |
| medium | 229 | 0.00104839 | 0.00201941 |
| high | 650 | 0.00267778 | 0.00733629 |
| extreme | 140 | 0.0050073 | 0.0174856 |
| all | 1008 | 0.00205157 | 0.00487486 |

## Paired inference

All 36 statistics and raw/adjusted p-values appear in [DM results](d1_dm.csv). The main statistic for RMSE uses squared-error loss. The bootstrap intervals below use actual trading-session adjacency, contiguous runs within fold, and 5,000 paired resamples. The intervals are pointwise and conditional on fitted forecasts. At length 60, the 52-session run contributes its fixed observed weight in every replicate.

| reference | metric | block | lower | upper |
|---|---|---|---|---|
| Ridge | rmse | 5 | 0.000436263 | 0.00330381 |
| Ridge | mae | 5 | 0.000186082 | 0.00147877 |
| Ridge | qlike | 5 | -0.492141 | 0.0362267 |
| Ridge | rmse | 20 | -0.000100875 | 0.00377428 |
| Ridge | mae | 20 | -5.46003e-05 | 0.00166454 |
| Ridge | qlike | 20 | -0.511789 | 0.0508308 |
| Ridge | rmse | 60 | -2.99243e-05 | 0.00256554 |
| Ridge | mae | 60 | -2.01147e-05 | 0.00119677 |
| Ridge | qlike | 60 | -0.431725 | -0.0860624 |
| XGB fixed | rmse | 5 | -0.00155318 | 0.00255563 |
| XGB fixed | mae | 5 | -0.000125605 | 0.00125826 |
| XGB fixed | qlike | 5 | -0.132661 | 0.0436159 |
| XGB fixed | rmse | 20 | -0.00140279 | 0.00290189 |
| XGB fixed | mae | 20 | -0.000243736 | 0.00136695 |
| XGB fixed | qlike | 20 | -0.0689257 | 0.0532297 |
| XGB fixed | rmse | 60 | -0.00137631 | 0.00205531 |
| XGB fixed | mae | 60 | -0.00029609 | 0.00103241 |
| XGB fixed | qlike | 60 | -0.0521579 | 0.0484647 |
| XGB tuned | rmse | 5 | -0.00166176 | 0.0026934 |
| XGB tuned | mae | 5 | -5.96126e-05 | 0.0012226 |
| XGB tuned | qlike | 5 | -0.196657 | 0.0290529 |
| XGB tuned | rmse | 20 | -0.00143086 | 0.00311176 |
| XGB tuned | mae | 20 | -0.000181797 | 0.00134913 |
| XGB tuned | qlike | 20 | -0.117782 | 0.0390502 |
| XGB tuned | rmse | 60 | -0.00123026 | 0.00216394 |
| XGB tuned | mae | 60 | -0.000129715 | 0.000980693 |
| XGB tuned | qlike | 60 | -0.100456 | 0.0192383 |

## Regimes and tail behavior

Training-window RV22 terciles define forecast-time regimes. The extreme subset uses outer-training target quantiles and retrospective scoring targets. All models share the same memberships.

| regime | model | n | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|---|
| low | Ridge | 129 | 0.00754734 | 0.00500278 | 0.668011 | 0 | 0 |
| low | XGB fixed | 129 | 0.00752736 | 0.00488658 | 0.700217 | 0 | 0 |
| low | XGB tuned | 129 | 0.00758281 | 0.00499401 | 0.729611 | 0 | 0 |
| low | MLP | 129 | 0.00736269 | 0.00482348 | 0.610576 | 0 | 0 |
| medium | Ridge | 229 | 0.0101652 | 0.00652012 | 1.52562 | 0 | 0 |
| medium | XGB fixed | 229 | 0.00990359 | 0.00629609 | 1.00942 | 0 | 0 |
| medium | XGB tuned | 229 | 0.0099415 | 0.00630524 | 1.06054 | 0 | 0 |
| medium | MLP | 229 | 0.00996411 | 0.00635194 | 1.08324 | 0 | 0 |
| high | Ridge | 650 | 0.0168085 | 0.00964647 | 0.632493 | 0 | 0 |
| high | XGB fixed | 650 | 0.0192867 | 0.010198 | 0.602667 | 0 | 0 |
| high | XGB tuned | 650 | 0.0193067 | 0.0101587 | 0.643498 | 0 | 0 |
| high | MLP | 650 | 0.0191917 | 0.0109587 | 0.51076 | 0 | 0 |
| extreme | Ridge | 140 | 0.0346643 | 0.0250804 | 3.78203 | 0 | 0 |
| extreme | XGB fixed | 140 | 0.0397165 | 0.0284211 | 3.09562 | 0 | 0 |
| extreme | XGB tuned | 140 | 0.0398223 | 0.0279514 | 3.33037 | 0 | 0 |
| extreme | MLP | 140 | 0.0391275 | 0.0293719 | 2.55983 | 0 | 0 |

| regime | model | abs_p95 | abs_p99 | abs_max | under_p99 | worst_under |
|---|---|---|---|---|---|---|
| extreme | Ridge | 0.0637271 | 0.123356 | 0.140715 | 0.123356 | 0.140715 |
| extreme | XGB fixed | 0.0695747 | 0.157461 | 0.1621 | 0.157461 | 0.1621 |
| extreme | XGB tuned | 0.0718604 | 0.160243 | 0.164364 | 0.160243 | 0.164364 |
| extreme | MLP | 0.0782217 | 0.129793 | 0.143527 | 0.129793 | 0.143527 |
| all | Ridge | 0.0242898 | 0.058787 | 0.140715 | 0.0545893 | 0.140715 |
| all | XGB fixed | 0.0273727 | 0.0604041 | 0.1621 | 0.0520885 | 0.1621 |
| all | XGB tuned | 0.0270699 | 0.0558496 | 0.164364 | 0.0518337 | 0.164364 |
| all | MLP | 0.0304055 | 0.0651202 | 0.143527 | 0.0507514 | 0.143527 |

## Runtime and audit scope

The inner searches took 607.27 seconds in total, including search bookkeeping and validation. Outer fits took 29.92 seconds in total. Inner and outer training used 614,576 and 26,920 optimizer steps across 23,306 and 811 epochs. The median recorded outer inference call was 0.194 ms for a prepared 252-row float32 tensor, including original-unit conversion. These single-call timings exclude disk I/O and feature scaling. The 20 model files occupy 145,524 bytes. The run used CPU with two intra-op and one inter-op thread. Available memory before training was 2.41 GiB.

The run used the D0 protocol, including the original complete-case sample and five-session gaps. The final five targets retain the upstream provenance limitation explained in D0. Private archives contain the dated forecasts, validation predictions, loss trajectories and fitted objects. Aggregate figures and tables share this directory. D1 provides the conventional control for D2 because its predictor set, search budget, seed ensemble and evaluation protocol are fixed. Its measured performance sets the comparison baseline.

See [audit](d1_audit.md), [reproducibility manifest](d1_reproducibility.json) and [methodology](../../../docs/deep_learning_methodology.md).

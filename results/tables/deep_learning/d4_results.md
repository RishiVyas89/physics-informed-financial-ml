# D4-B matched LSTM physics ablations

Each forecast uses the same 1,008 development scoring origins. L1 was retuned after 19 training origins were excluded per training partition. The four augmentations use complete Hurst (L2), entropy (L3), diffusion (L4) or combined physics (L5) features.

## Effect of rematching the conventional reference

| metric | D3 | matched_L1 | change_pct |
|---|---|---|---|
| rmse | 0.01740704 | 0.01848144 | 6.172237 |
| mae | 0.008965089 | 0.009339459 | 4.175864 |
| qlike | 0.8568213 | 1.094248 | 27.71017 |

Both the training population and the resulting validation selection can change in this comparison. Neither baseline uses physics features.

## Pooled forecasting results

| group | phase | rmse | mae | qlike | qlike_floor_count | negative_count | rmse_pct | mae_pct | qlike_pct |
|---|---|---|---|---|---|---|---|---|---|
| L1 | tuned | 0.01848144 | 0.009339459 | 1.094248 | 0 | 0 | 0 | 0 | 0 |
| L2 | tuned | 0.01943837 | 0.01000553 | 1.523641 | 0 | 0 | 5.17777 | 7.131819 | 39.24094 |
| L2 | controlled | 0.02008457 | 0.01057119 | 1.860641 | 0 | 0 | 8.674259 | 13.1885 | 70.03838 |
| L3 | tuned | 0.01905966 | 0.01016758 | 2.397789 | 0 | 0 | 3.128666 | 8.866897 | 119.1266 |
| L3 | controlled | 0.01964275 | 0.01072701 | 4.942033 | 0 | 0 | 6.28363 | 14.85691 | 351.6374 |
| L4 | tuned | 0.01845985 | 0.009687947 | 1.224018 | 0 | 0 | -0.1168038 | 3.731356 | 11.85925 |
| L4 | controlled | 0.02011172 | 0.01071141 | 2.126798 | 0 | 0 | 8.821195 | 14.6898 | 94.36164 |
| L5 | tuned | 0.01890501 | 0.01049557 | 1.184188 | 0 | 0 | 2.291854 | 12.3788 | 8.219327 |
| L5 | controlled | 0.02187588 | 0.01219726 | 893101.9 | 1 | 1 | 18.36676 | 30.59918 | 8.161778e+07 |

Percentage differences use the new matched L1 denominator. Negative values favor augmentation. Tuned rows are primary. Controlled rows inherit L1 hyperparameters and epochs, but the input width changes parameter count and initialization geometry.

## Fold scores

| group | phase | fold | rmse | mae | qlike | qlike_floor_count | negative_count | rmse_pct | mae_pct | qlike_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | tuned | 1 | 0.02724305 | 0.01024427 | 1.761442 | 0 | 0 | 0 | 0 | 0 |
| L1 | tuned | 2 | 0.02073931 | 0.0123596 | 1.883068 | 0 | 0 | 0 | 0 | 0 |
| L1 | tuned | 3 | 0.006968791 | 0.005428022 | 0.4126642 | 0 | 0 | 0 | 0 | 0 |
| L1 | tuned | 4 | 0.01205769 | 0.009325949 | 0.3198178 | 0 | 0 | 0 | 0 | 0 |
| L2 | tuned | 1 | 0.02919945 | 0.01135779 | 3.195855 | 0 | 0 | 7.18128 | 10.86969 | 81.43403 |
| L2 | tuned | 2 | 0.02072782 | 0.01255486 | 1.24349 | 0 | 0 | -0.05541532 | 1.57984 | -33.9647 |
| L2 | tuned | 3 | 0.008607699 | 0.00639486 | 0.9641493 | 0 | 0 | 23.51782 | 17.81198 | 133.6401 |
| L2 | tuned | 4 | 0.01245223 | 0.009714623 | 0.6910708 | 0 | 0 | 3.272031 | 4.167653 | 116.0827 |
| L2 | controlled | 1 | 0.02997887 | 0.01157021 | 4.329773 | 0 | 0 | 10.04227 | 12.94327 | 145.8085 |
| L2 | controlled | 2 | 0.02143936 | 0.01402221 | 1.375831 | 0 | 0 | 3.375465 | 13.45201 | -26.93676 |
| L2 | controlled | 3 | 0.008637397 | 0.006448235 | 0.7980978 | 0 | 0 | 23.94397 | 18.79531 | 93.40125 |
| L2 | controlled | 4 | 0.01343787 | 0.01024412 | 0.938865 | 0 | 0 | 11.44646 | 9.845279 | 193.5625 |
| L3 | tuned | 1 | 0.02691399 | 0.01041109 | 1.555954 | 0 | 0 | -1.20785 | 1.628494 | -11.66588 |
| L3 | tuned | 2 | 0.02294844 | 0.01473487 | 7.229315 | 0 | 0 | 10.6519 | 19.21808 | 283.9115 |
| L3 | tuned | 3 | 0.009396563 | 0.007530735 | 0.5512391 | 0 | 0 | 34.83778 | 38.73811 | 33.58053 |
| L3 | tuned | 4 | 0.01066742 | 0.007993613 | 0.2546466 | 0 | 0 | -11.53022 | -14.28634 | -20.3776 |
| L3 | controlled | 1 | 0.02826813 | 0.01169993 | 2.132694 | 0 | 0 | 3.762747 | 14.20951 | 21.07661 |
| L3 | controlled | 2 | 0.02301198 | 0.01487887 | 16.88038 | 0 | 0 | 10.9583 | 20.38313 | 796.4296 |
| L3 | controlled | 3 | 0.009742987 | 0.007792366 | 0.5227733 | 0 | 0 | 39.80885 | 43.55812 | 26.68248 |
| L3 | controlled | 4 | 0.01094464 | 0.008536892 | 0.2322833 | 0 | 0 | -9.231046 | -8.460875 | -27.37009 |
| L4 | tuned | 1 | 0.02679868 | 0.01073081 | 2.039764 | 0 | 0 | -1.631103 | 4.749412 | 15.80085 |
| L4 | tuned | 2 | 0.02122553 | 0.012702 | 1.863761 | 0 | 0 | 2.344431 | 2.77035 | -1.025304 |
| L4 | tuned | 3 | 0.0076861 | 0.006031838 | 0.5549555 | 0 | 0 | 10.29316 | 11.12406 | 34.48112 |
| L4 | tuned | 4 | 0.01163169 | 0.00928714 | 0.4375893 | 0 | 0 | -3.533088 | -0.4161418 | 36.82458 |
| L4 | controlled | 1 | 0.02921282 | 0.01198015 | 5.093437 | 0 | 0 | 7.230365 | 16.94494 | 189.1629 |
| L4 | controlled | 2 | 0.02288744 | 0.01407511 | 2.193884 | 0 | 0 | 10.3578 | 13.87998 | 16.5058 |
| L4 | controlled | 3 | 0.008033183 | 0.006362622 | 0.5825417 | 0 | 0 | 15.27369 | 17.21806 | 41.16604 |
| L4 | controlled | 4 | 0.0132729 | 0.01042774 | 0.6373312 | 0 | 0 | 10.07829 | 11.8143 | 99.27949 |
| L5 | tuned | 1 | 0.02766947 | 0.01094776 | 2.347243 | 0 | 0 | 1.565256 | 6.867227 | 33.25691 |
| L5 | tuned | 2 | 0.02016116 | 0.01360363 | 0.8147542 | 0 | 0 | -2.787687 | 10.06528 | -56.73262 |
| L5 | tuned | 3 | 0.007186833 | 0.005939214 | 0.3492636 | 0 | 0 | 3.128822 | 9.417659 | -15.36374 |
| L5 | tuned | 4 | 0.01434834 | 0.01149168 | 1.225491 | 0 | 0 | 18.99734 | 23.22266 | 283.184 |
| L5 | controlled | 1 | 0.03169775 | 0.01217548 | 13.34851 | 0 | 0 | 16.35172 | 18.85162 | 657.8173 |
| L5 | controlled | 2 | 0.02383369 | 0.01558332 | 3572386 | 1 | 1 | 14.92038 | 26.08274 | 1.897108e+08 |
| L5 | controlled | 3 | 0.009071281 | 0.007451709 | 0.4538401 | 0 | 0 | 30.17008 | 37.28223 | 9.978065 |
| L5 | controlled | 4 | 0.01609771 | 0.01357852 | 8.462298 | 0 | 0 | 33.50567 | 45.59935 | 2545.975 |

## Selected configurations and epochs

| fold | group | phase | id | length | hidden | lr | weight_decay | epochs | parameters |
|---|---|---|---|---|---|---|---|---|---|
| 1 | L1 | tuned | 14 | 20 | 16 | 0.001 | 0.01 | [21, 57, 43, 36, 52] | 1681 |
| 1 | L2 | tuned | 13 | 20 | 16 | 0.001 | 0.0001 | [22, 39, 36, 48, 31] | 1937 |
| 1 | L2 | controlled | 14 | 20 | 16 | 0.001 | 0.01 | [21, 57, 43, 36, 52] | 1937 |
| 1 | L3 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [7, 12, 16, 88, 11] | 2193 |
| 1 | L3 | controlled | 14 | 20 | 16 | 0.001 | 0.01 | [21, 57, 43, 36, 52] | 2193 |
| 1 | L4 | tuned | 5 | 5 | 16 | 0.001 | 0.0001 | [30, 44, 38, 35, 24] | 1937 |
| 1 | L4 | controlled | 14 | 20 | 16 | 0.001 | 0.01 | [21, 57, 43, 36, 52] | 1937 |
| 1 | L5 | tuned | 1 | 5 | 8 | 0.001 | 0.0001 | [17, 18, 23, 13, 39] | 1097 |
| 1 | L5 | controlled | 14 | 20 | 16 | 0.001 | 0.01 | [21, 57, 43, 36, 52] | 2705 |
| 2 | L1 | tuned | 2 | 5 | 8 | 0.001 | 0.01 | [95, 130, 114, 195, 116] | 585 |
| 2 | L2 | tuned | 5 | 5 | 16 | 0.001 | 0.0001 | [9, 18, 19, 18, 11] | 1937 |
| 2 | L2 | controlled | 2 | 5 | 8 | 0.001 | 0.01 | [95, 130, 114, 195, 116] | 713 |
| 2 | L3 | tuned | 13 | 20 | 16 | 0.001 | 0.0001 | [17, 22, 20, 13, 14] | 2193 |
| 2 | L3 | controlled | 2 | 5 | 8 | 0.001 | 0.01 | [95, 130, 114, 195, 116] | 841 |
| 2 | L4 | tuned | 5 | 5 | 16 | 0.001 | 0.0001 | [19, 31, 22, 13, 21] | 1937 |
| 2 | L4 | controlled | 2 | 5 | 8 | 0.001 | 0.01 | [95, 130, 114, 195, 116] | 713 |
| 2 | L5 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [13, 18, 8, 25, 11] | 2705 |
| 2 | L5 | controlled | 2 | 5 | 8 | 0.001 | 0.01 | [95, 130, 114, 195, 116] | 1097 |
| 3 | L1 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [16, 16, 13, 41, 13] | 1681 |
| 3 | L2 | tuned | 5 | 5 | 16 | 0.001 | 0.0001 | [12, 11, 18, 20, 16] | 1937 |
| 3 | L2 | controlled | 6 | 5 | 16 | 0.001 | 0.01 | [16, 16, 13, 41, 13] | 1937 |
| 3 | L3 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [24, 11, 33, 12, 10] | 2193 |
| 3 | L3 | controlled | 6 | 5 | 16 | 0.001 | 0.01 | [16, 16, 13, 41, 13] | 2193 |
| 3 | L4 | tuned | 5 | 5 | 16 | 0.001 | 0.0001 | [17, 11, 33, 9, 10] | 1937 |
| 3 | L4 | controlled | 6 | 5 | 16 | 0.001 | 0.01 | [16, 16, 13, 41, 13] | 1937 |
| 3 | L5 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [15, 11, 13, 17, 17] | 2705 |
| 3 | L5 | controlled | 6 | 5 | 16 | 0.001 | 0.01 | [16, 16, 13, 41, 13] | 2705 |
| 4 | L1 | tuned | 13 | 20 | 16 | 0.001 | 0.0001 | [36, 6, 4, 6, 32] | 1681 |
| 4 | L2 | tuned | 14 | 20 | 16 | 0.001 | 0.01 | [5, 7, 11, 5, 9] | 1937 |
| 4 | L2 | controlled | 13 | 20 | 16 | 0.001 | 0.0001 | [36, 6, 4, 6, 32] | 1937 |
| 4 | L3 | tuned | 13 | 20 | 16 | 0.001 | 0.0001 | [7, 7, 7, 4, 4] | 2193 |
| 4 | L3 | controlled | 13 | 20 | 16 | 0.001 | 0.0001 | [36, 6, 4, 6, 32] | 2193 |
| 4 | L4 | tuned | 6 | 5 | 16 | 0.001 | 0.01 | [4, 8, 15, 7, 6] | 1937 |
| 4 | L4 | controlled | 13 | 20 | 16 | 0.001 | 0.0001 | [36, 6, 4, 6, 32] | 1937 |
| 4 | L5 | tuned | 14 | 20 | 16 | 0.001 | 0.01 | [4, 17, 5, 5, 6] | 2705 |
| 4 | L5 | controlled | 13 | 20 | 16 | 0.001 | 0.0001 | [36, 6, 4, 6, 32] | 2705 |

Epoch lists follow seeds 42, 123, 2026, 31415 and 27182.

## Inference

0 of 48 DM tests passed one global Holm correction at 5%. The smallest raw p-value was 0.00169302; the smallest adjusted p-value was 0.0812647. Loss differences are tuned augmentation minus matched L1.

No adjusted test crossed the threshold.

Of 36 pointwise 95% paired bootstrap intervals, 0 lie below zero and 14 above zero. Each interval is conditional on the fitted forecasts. Repeated block lengths are sensitivity analyses.

[All 48 DM tests](d4_dm.csv) · [All 36 intervals](d4_bootstrap.csv)

## Volatility regimes and tails

| group | phase | regime | n | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|---|---|
| L1 | tuned | extreme | 140 | 0.04614694 | 0.03333502 | 5.761603 | 0 | 0 |
| L2 | tuned | extreme | 140 | 0.04831069 | 0.03459447 | 7.039468 | 0 | 0 |
| L2 | controlled | extreme | 140 | 0.04905458 | 0.03508457 | 9.274939 | 0 | 0 |
| L3 | tuned | extreme | 140 | 0.04748731 | 0.0363189 | 14.18505 | 0 | 0 |
| L3 | controlled | extreme | 140 | 0.04779287 | 0.03413861 | 8.716544 | 0 | 0 |
| L4 | tuned | extreme | 140 | 0.04586595 | 0.03340223 | 5.947414 | 0 | 0 |
| L4 | controlled | extreme | 140 | 0.04965886 | 0.03571586 | 11.70015 | 0 | 0 |
| L5 | tuned | extreme | 140 | 0.04594758 | 0.03305203 | 5.10174 | 0 | 0 |
| L5 | controlled | extreme | 140 | 0.05288543 | 0.03818021 | 29.61899 | 0 | 0 |

Regime terciles use lagged volatility on the matched outer training population. Extreme membership uses subsequently realized five-session targets and fold-specific training 95th percentiles. It is retrospective and descriptive.

| group | phase | regime | n | abs_p95 | abs_p99 | worst_abs | under_p99 | worst_under |
|---|---|---|---|---|---|---|---|---|
| L1 | tuned | all | 1008 | 0.03117187 | 0.06926126 | 0.1769136 | 0.06926126 | 0.1769136 |
| L2 | tuned | all | 1008 | 0.03086 | 0.08050058 | 0.1810184 | 0.08050058 | 0.1810184 |
| L2 | controlled | all | 1008 | 0.03354801 | 0.07723879 | 0.1856013 | 0.07723879 | 0.1856013 |
| L3 | tuned | all | 1008 | 0.03404994 | 0.07706035 | 0.1699699 | 0.07706035 | 0.1699699 |
| L3 | controlled | all | 1008 | 0.0284099 | 0.08228896 | 0.1791113 | 0.08228896 | 0.1791113 |
| L4 | tuned | all | 1008 | 0.03031837 | 0.07569228 | 0.1694891 | 0.07569228 | 0.1694891 |
| L4 | controlled | all | 1008 | 0.0330385 | 0.08332259 | 0.1819582 | 0.08332259 | 0.1819582 |
| L5 | tuned | all | 1008 | 0.02925269 | 0.0754447 | 0.1713117 | 0.0754447 | 0.1713117 |
| L5 | controlled | all | 1008 | 0.03438654 | 0.09005402 | 0.1927473 | 0.09005402 | 0.1927473 |

Positive underprediction errors equal realized minus forecast volatility. [All regimes](d4_regimes.csv) · [Tail quantiles](d4_tails.csv)

## Seed sensitivity and convergence

| group | phase | regime | n | mean_sd | p95_sd |
|---|---|---|---|---|---|
| L1 | tuned | all | 1008 | 0.002476872 | 0.006608892 |
| L2 | tuned | all | 1008 | 0.003582298 | 0.0067514 |
| L2 | controlled | all | 1008 | 0.007628305 | 0.02316518 |
| L3 | tuned | all | 1008 | 0.005284151 | 0.009177527 |
| L3 | controlled | all | 1008 | 0.009130451 | 0.01861841 |
| L4 | tuned | all | 1008 | 0.002418377 | 0.006164293 |
| L4 | controlled | all | 1008 | 0.005722036 | 0.01309324 |
| L5 | tuned | all | 1008 | 0.00732957 | 0.01567582 |
| L5 | controlled | all | 1008 | 0.01140764 | 0.02017635 |

| group | inner_fits | median_best | median_stop | late_flags |
|---|---|---|---|---|
| L1 | 320 | 49 | 69 | 312 |
| L2 | 320 | 31 | 51 | 320 |
| L3 | 320 | 23 | 43 | 320 |
| L4 | 320 | 32 | 52 | 318 |
| L5 | 320 | 22 | 42 | 320 |

The late flag compares terminal training MSE and validation RMSE with the selected epoch. Lower training MSE and higher validation RMSE flag deterioration after the retained checkpoint. [Seed-specific scores](d4_seeds.csv) · [All trial statistics](d4_trials.csv) · [Selected inner curves for seed 42](d4_winner_curves.csv)

## Cross-family comparison

| group | family | rmse | mae | qlike | qlike_floor_count | negative_count | rmse_pct | mae_pct | qlike_pct |
|---|---|---|---|---|---|---|---|---|---|
| L1 | Ridge | 0.01459275 | 0.008341934 | 0.8399417 | 0 | 0 | 0 | 0 | 0 |
| L1 | XGBoost | 0.016437 | 0.008622311 | 0.7492625 | 0 | 0 | 0 | 0 | 0 |
| L1 | MLP | 0.01634018 | 0.009126948 | 0.6535909 | 0 | 0 | 0 | 0 | 0 |
| L1 | LSTM | 0.01848144 | 0.009339459 | 1.094248 | 0 | 0 | 0 | 0 | 0 |
| L2 | Ridge | 0.01493448 | 0.008454921 | 0.6603897 | 0 | 0 | 2.341816 | 1.354439 | -21.37672 |
| L2 | XGBoost | 0.01674042 | 0.009008285 | 0.8099382 | 0 | 0 | 1.84596 | 4.476465 | 8.098058 |
| L2 | MLP | 0.01950972 | 0.01277835 | 0.8331577 | 0 | 0 | 19.39722 | 40.00678 | 27.47389 |
| L2 | LSTM | 0.01943837 | 0.01000553 | 1.523641 | 0 | 0 | 5.17777 | 7.131819 | 39.24094 |
| L3 | Ridge | 0.01527492 | 0.009107055 | 0.5528368 | 0 | 0 | 4.674745 | 9.171985 | -34.18153 |
| L3 | XGBoost | 0.01722892 | 0.00968511 | 0.711087 | 0 | 0 | 4.817886 | 12.32616 | -5.095071 |
| L3 | MLP | 0.01942802 | 0.0130382 | 0.7597266 | 0 | 0 | 18.8972 | 42.85383 | 16.23885 |
| L3 | LSTM | 0.01905966 | 0.01016758 | 2.397789 | 0 | 0 | 3.128666 | 8.866897 | 119.1266 |
| L4 | Ridge | 0.01478582 | 0.008375427 | 0.7650513 | 0 | 0 | 1.32305 | 0.4014947 | -8.916148 |
| L4 | XGBoost | 0.0166852 | 0.00885494 | 0.7214408 | 0 | 0 | 1.510013 | 2.697996 | -3.713208 |
| L4 | MLP | 0.01653512 | 0.009488832 | 0.737746 | 0 | 0 | 1.193004 | 3.965001 | 12.87581 |
| L4 | LSTM | 0.01845985 | 0.009687947 | 1.224018 | 0 | 0 | -0.1168038 | 3.731356 | 11.85925 |
| L5 | Ridge | 0.01566559 | 0.009461101 | 0.4913984 | 0 | 0 | 7.351849 | 13.41615 | -41.49613 |
| L5 | XGBoost | 0.01692724 | 0.008937731 | 0.7269942 | 0 | 0 | 2.982523 | 3.658193 | -2.972033 |
| L5 | MLP | 0.02675806 | 0.01847389 | 0.7417886 | 0 | 0 | 63.75624 | 102.4103 | 13.49434 |
| L5 | LSTM | 0.01890501 | 0.01049557 | 1.184188 | 0 | 0 | 2.291854 | 12.3788 | 8.219327 |

Percentage changes use each family's own conventional reference. Forecast dates, fold assignments and actual targets align. Historical Ridge, XGBoost and MLP used the original larger training partitions; their differences from D4 also reflect model capacity, selection and optimization. These repeated development analyses support no causal or physical mechanism claims. The terminal five development targets retain their documented reconstruction limitation.

[Audit](d4_audit.md) · [Reproducibility](d4_reproducibility.json)

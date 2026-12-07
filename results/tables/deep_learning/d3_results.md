# D3 conventional sequence forecasting

All models were compared on the same 1,008 out-of-fold development forecasts. Lower values are favorable. The LSTM uses five raw original-unit seed forecasts per origin.

## Pooled scores

| model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|
| Ridge | 0.01459275 | 0.008341934 | 0.8399417 | 0 | 0 |
| XGB fixed | 0.01641341 | 0.008631823 | 0.7075587 | 0 | 0 |
| XGB tuned | 0.016437 | 0.008622311 | 0.7492625 | 0 | 0 |
| MLP | 0.01634018 | 0.009126948 | 0.6535909 | 0 | 0 |
| LSTM | 0.01740704 | 0.008965089 | 0.8568213 | 0 | 0 |
| Flat | 0.01674139 | 0.009451889 | 0.8336324 | 0 | 0 |

## Percentage differences

Entries give 100 × (model / reference − 1).

| model | reference | rmse | mae | qlike |
|---|---|---|---|---|
| LSTM | Ridge | 19.28553 | 7.470144 | 2.009619 |
| LSTM | XGB fixed | 6.053772 | 3.860899 | 21.09544 |
| LSTM | XGB tuned | 5.901533 | 3.975479 | 14.3553 |
| LSTM | MLP | 6.529046 | -1.77342 | 31.09444 |
| LSTM | Flat | 3.97603 | -5.150295 | 2.781678 |
| Flat | Ridge | 14.72406 | 13.30572 | -0.751164 |
| Flat | XGB fixed | 1.998289 | 9.500498 | 17.81812 |
| Flat | XGB tuned | 1.851872 | 9.6213 | 11.26039 |
| Flat | MLP | 2.455389 | 3.560238 | 27.54651 |

The LSTM had lower RMSE against none, lower MAE against MLP, Flat and lower QLIKE against none. The flattened model inherited the LSTM winner and had its own stopping epochs. Its unequal capacity in three of four architecture pairs and limited tuning prevent a causal interpretation of recurrence.

## Selected settings

Epoch lists follow seeds 42, 123, 2026, 31415 and 27182. Hidden denotes the recurrent hidden size used to identify the architecture pair. Flat widths are given in the D3-A design.

| fold | model | id | length | hidden | lr | weight_decay | epochs |
|---|---|---|---|---|---|---|---|
| 1 | LSTM | 10 | 20 | 8 | 0.001 | 0.01 | [48, 69, 28, 82, 75] |
| 1 | Flat | 10 | 20 | 8 | 0.001 | 0.01 | [62, 52, 16, 17, 62] |
| 2 | LSTM | 6 | 5 | 16 | 0.001 | 0.01 | [45, 70, 30, 66, 70] |
| 2 | Flat | 6 | 5 | 16 | 0.001 | 0.01 | [6, 6, 6, 7, 5] |
| 3 | LSTM | 6 | 5 | 16 | 0.001 | 0.01 | [21, 19, 10, 45, 43] |
| 3 | Flat | 6 | 5 | 16 | 0.001 | 0.01 | [13, 10, 7, 9, 11] |
| 4 | LSTM | 13 | 20 | 16 | 0.001 | 0.0001 | [24, 32, 4, 6, 23] |
| 4 | Flat | 13 | 20 | 16 | 0.001 | 0.0001 | [33, 21, 34, 14, 45] |

## Four scoring folds

| fold | model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|
| 1 | Ridge | 0.02121268 | 0.009295559 | 0.7697896 | 0 | 0 |
| 1 | XGB fixed | 0.02524358 | 0.0101812 | 1.136346 | 0 | 0 |
| 1 | XGB tuned | 0.02571692 | 0.01030641 | 1.238295 | 0 | 0 |
| 1 | MLP | 0.02162929 | 0.009311332 | 0.7993915 | 0 | 0 |
| 1 | LSTM | 0.0261257 | 0.01006367 | 1.25635 | 0 | 0 |
| 1 | Flat | 0.02222134 | 0.009342056 | 1.026426 | 0 | 0 |
| 2 | Ridge | 0.01453129 | 0.009373829 | 1.757275 | 0 | 0 |
| 2 | XGB fixed | 0.01397005 | 0.009030887 | 0.9122798 | 0 | 0 |
| 2 | XGB tuned | 0.01411542 | 0.009174431 | 0.9641776 | 0 | 0 |
| 2 | MLP | 0.01979191 | 0.01210466 | 0.9786092 | 0 | 0 |
| 2 | LSTM | 0.01847274 | 0.01119917 | 1.429731 | 0 | 0 |
| 2 | Flat | 0.02012344 | 0.01259753 | 1.370384 | 0 | 0 |
| 3 | Ridge | 0.007074213 | 0.005552194 | 0.4437948 | 0 | 0 |
| 3 | XGB fixed | 0.006662905 | 0.005133013 | 0.379222 | 0 | 0 |
| 3 | XGB tuned | 0.006762312 | 0.00527774 | 0.3798428 | 0 | 0 |
| 3 | MLP | 0.006985844 | 0.005440464 | 0.4112379 | 0 | 0 |
| 3 | LSTM | 0.006974672 | 0.005427426 | 0.4132036 | 0 | 0 |
| 3 | Flat | 0.007251447 | 0.00563109 | 0.4478929 | 0 | 0 |
| 4 | Ridge | 0.01185801 | 0.009146156 | 0.3889071 | 0 | 0 |
| 4 | XGB fixed | 0.01417057 | 0.01018219 | 0.4023869 | 0 | 0 |
| 4 | XGB tuned | 0.01320479 | 0.009730665 | 0.4147346 | 0 | 0 |
| 4 | MLP | 0.01263558 | 0.009651338 | 0.425125 | 0 | 0 |
| 4 | LSTM | 0.01181436 | 0.009170085 | 0.3280009 | 0 | 0 |
| 4 | Flat | 0.01302968 | 0.01023688 | 0.489827 | 0 | 0 |

The LSTM had lower RMSE than the control in 3 of four folds. The larger errors in fold 1 reversed that ordering in pooled RMSE. Pooling averages squared errors across individual origins before taking the square root.

## Statistical inference

The global Holm family contains 48 tests. 0 passed 5% (0 favoring LSTM and 0 favoring a historical reference). The minimum raw p-value was 0.0347854 and the minimum adjusted p-value was 1. Positive loss differences favor the reference. These tests concern repeated development-stage comparisons.

No adjusted test crossed 0.05.

Of 36 paired pointwise 95% bootstrap intervals conditional on fitted forecasts, 2 lay entirely below zero and 5 entirely above. Block lengths are sensitivity settings for the same paired forecasts.

Pointwise intervals below zero

| reference | metric | block | lower | upper |
|---|---|---|---|---|
| Ridge | qlike | 60 | -0.3026285 | -0.04328563 |
| MLP | mae | 60 | -0.0007963156 | -7.79637e-05 |

## Volatility regimes

| regime | n | model | rmse | mae | qlike | qlike_floor_count | negative_count |
|---|---|---|---|---|---|---|---|
| low | 129 | Ridge | 0.007547342 | 0.005002777 | 0.6680106 | 0 | 0 |
| low | 129 | XGB fixed | 0.007527358 | 0.004886579 | 0.700217 | 0 | 0 |
| low | 129 | XGB tuned | 0.007582808 | 0.004994006 | 0.7296115 | 0 | 0 |
| low | 129 | MLP | 0.007362686 | 0.004823478 | 0.6105758 | 0 | 0 |
| low | 129 | LSTM | 0.007365352 | 0.004920057 | 0.6171052 | 0 | 0 |
| low | 129 | Flat | 0.007368472 | 0.004952314 | 0.587641 | 0 | 0 |
| medium | 229 | Ridge | 0.0101652 | 0.006520116 | 1.525622 | 0 | 0 |
| medium | 229 | XGB fixed | 0.009903588 | 0.006296085 | 1.009421 | 0 | 0 |
| medium | 229 | XGB tuned | 0.009941502 | 0.006305238 | 1.060537 | 0 | 0 |
| medium | 229 | MLP | 0.009964114 | 0.006351936 | 1.083238 | 0 | 0 |
| medium | 229 | LSTM | 0.01000719 | 0.006262432 | 1.18776 | 0 | 0 |
| medium | 229 | Flat | 0.01041716 | 0.00623714 | 1.655019 | 0 | 0 |
| high | 650 | Ridge | 0.01680846 | 0.009646469 | 0.6324931 | 0 | 0 |
| high | 650 | XGB fixed | 0.01928671 | 0.01019801 | 0.6026672 | 0 | 0 |
| high | 650 | XGB tuned | 0.01930668 | 0.01015871 | 0.6434982 | 0 | 0 |
| high | 650 | MLP | 0.01919169 | 0.01095868 | 0.5107598 | 0 | 0 |
| high | 650 | LSTM | 0.02058745 | 0.01072004 | 0.7878034 | 0 | 0 |
| high | 650 | Flat | 0.01963756 | 0.01147746 | 0.5930712 | 0 | 0 |
| extreme | 140 | Ridge | 0.03466431 | 0.02508038 | 3.782033 | 0 | 0 |
| extreme | 140 | XGB fixed | 0.03971651 | 0.02842112 | 3.095625 | 0 | 0 |
| extreme | 140 | XGB tuned | 0.03982225 | 0.02795137 | 3.33037 | 0 | 0 |
| extreme | 140 | MLP | 0.0391275 | 0.02937192 | 2.559833 | 0 | 0 |
| extreme | 140 | LSTM | 0.04327832 | 0.0313162 | 4.15979 | 0 | 0 |
| extreme | 140 | Flat | 0.03998175 | 0.03045127 | 3.402817 | 0 | 0 |

The LSTM had higher RMSE and QLIKE than the flattened control in the high-volatility regime. On the retrospective extreme subset its RMSE, MAE and QLIKE exceeded all five comparators.

Low, medium and high labels use lagged volatility and fold-specific outer-training terciles. The extreme subset uses subsequently realized targets and a training-target 95th percentile. Its 140 origins are retrospective and descriptive.

## Seed stability and convergence

| model | rmse_min | rmse_max | rmse_std | mae_min | mae_max | mae_std | qlike_min | qlike_max | qlike_std |
|---|---|---|---|---|---|---|---|---|---|
| Flat | 0.01612138 | 0.01858138 | 0.0009829654 | 0.009199338 | 0.01045691 | 0.0004876073 | 0.8531428 | 1.480127 | 0.2638121 |
| LSTM | 0.01714964 | 0.01828237 | 0.0004517211 | 0.00877893 | 0.009452308 | 0.0002743631 | 0.8674276 | 0.9925102 | 0.04968607 |

| regime | model | mean_seed_sd | p95_seed_sd |
|---|---|---|---|
| all | LSTM | 0.002066807 | 0.005039727 |
| all | Flat | 0.00273785 | 0.006497622 |
| low | LSTM | 0.0006705033 | 0.001229189 |
| low | Flat | 0.001320921 | 0.002266927 |
| medium | LSTM | 0.001005815 | 0.001911433 |
| medium | Flat | 0.001423383 | 0.002621412 |
| high | LSTM | 0.002717715 | 0.00629933 |
| high | Flat | 0.003482153 | 0.00802798 |
| extreme | LSTM | 0.003788277 | 0.01120689 |
| extreme | Flat | 0.005003002 | 0.01339927 |

| model | inner_fits | median_best_epoch | median_stop | overfit_flags |
|---|---|---|---|---|
| flat | 20 | 13.5 | 33.5 | 20 |
| lstm | 320 | 46 | 66 | 314 |

Seed standard deviations describe initialization sensitivity. Overfit flags count inner trials whose terminal training loss fell and terminal validation RMSE rose relative to the selected epoch. A flag describes a trajectory, and the retained checkpoint precedes that deterioration.

## Scope

The original test observations remain excluded. The final five development targets retain their documented reconstruction limitation. Directional and regime differences alone do not establish statistical superiority or trading performance.

[Fold figure](d3_fold_figure.pdf) · [Pooled figure](d3_pooled_figure.pdf) · [Pointwise intervals](d3_bootstrap_figure.pdf) · [Audit](d3_audit.md)

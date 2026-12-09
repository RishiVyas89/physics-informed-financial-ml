# D6-C robustness, regimes and forecasting failures

These are exploratory development-period results reconstructed from archived forecasts. There is no new training, inferential testing, or evaluation of the original test period.

## Representative panel and fold stability

The prespecified panel comprises `Ridge/E0 Conventional`, `Ridge/E3 Absolute Physics`, `Ridge/E5 All Physics`, `XGB/tuned/X1`, `XGB/tuned/X3`, `D1/MLP`, `D2/tuned/M10`, `D3/LSTM`, `D4/tuned/L1`, `D4/tuned/L4`, `D4/tuned/L5`, `D5/P1` through `D5/P5`. Ridge E3 combines absolute-return Hurst and permutation entropy. Ridge E5 includes the diffusion features. D4 L1 is the conventional model rematched under the D4 sequence rules. D3 LSTM is a distinct historical baseline.

Tuned absolute-Hurst XGBoost improved RMSE in three of four folds versus tuned X1, with its rank among the 71 forecasts ranging from 2 to 43. The absolute-Hurst-and-entropy Ridge also beat conventional Ridge in three folds. Tuned diffusion LSTM beat matched L1 in two folds and numerically improved pooled RMSE by 0.12%, while pooled MAE and QLIKE rose. Tuned all-physics MLP beat conventional MLP on RMSE in one fold and ranged from rank 18 to 71. The fold results are sensitive to changing volatility, loss concentration, training windows and selected settings. Shared scoring origins support paired description while training-population differences remain.

[Fold metrics](folds.csv) · [Fold ranks and wins](fold_stability.csv) · [Fold figure](../../figures/robustness/fold_stability.pdf)

## Observable regimes and retrospective extremes

The unified observable low, medium and high regimes contain 129, 224 and 655 origins. Tuned diffusion improved RMSE only in the observable high regime, from 0.021939 to 0.021872, and had higher QLIKE in all three observable regimes. The separate retrospective extreme subset contains 140 origins and requires later realizations. The overlapping five-session targets may describe the same episode. Within that subset, tuned combined-physics D4 L5 versus matched L1 changed RMSE from 0.046147 to 0.045948, MAE from 0.033335 to 0.033052 and QLIKE from 5.7616 to 5.1017. Severe underpredictions nevertheless rose from 68 to 74. These metrics describe different attributes of the same retrospective forecasts. Combined-physics L5 performed worse on all three pooled losses.

[Regime and extreme metrics](regimes.csv) · [Training thresholds](regime_thresholds.csv) · [Regime figure](../../figures/robustness/regime_and_extreme.pdf)

## Bias, calibration and failure concentration

Conventional Ridge averaged an error of −0.003278 volatility units, compared with −0.001226 for absolute-Hurst-and-entropy Ridge and +0.001583 for all-physics Ridge. Tuned M10 averaged +0.012854. Relative to the five-session trailing volatility at the origin, matched L1 underpredicted 79.5% of retrospectively rising outcomes and overpredicted 68.1% of retrospectively falling outcomes. Using information available at the origin, the underprediction frequencies were 55.2% when trailing volatility was rising and 54.8% when it was falling. These are distinct classifications.

The calibration curves summarize observed target means over forecast-based deciles. They pool across chronology and condition on the models' own forecast magnitude. In its highest forecast decile, tuned M10 averaged 0.09300 forecast volatility and 0.04566 realized volatility. Conventional Ridge averaged 0.05219 versus 0.05850 in its own highest decile. The worst 5% of squared errors contributed 70.4% of conventional Ridge squared loss and 77.7% of matched L1 squared loss. Among the latter's 51 largest squared errors, 49 were extreme origins and the longest within-fold consecutive run was 18 sessions. Large contributions can reflect overlapping targets and clustered volatility.

[Bias](bias.csv) · [Calibration bins](calibration.csv) · [Bias and calibration figure](../../figures/robustness/bias_and_calibration.pdf) · [Direction](failure_direction.csv) · [Concentration](error_concentration.csv) · [Concentration figure](../../figures/robustness/error_concentration.pdf)

## RMSE and QLIKE trade-offs

All-physics Ridge changed pooled RMSE from 0.014593 to 0.015666 and QLIKE from 0.83994 to 0.49140. On origins where its own forecasts still severely underestimated volatility, it contributed −0.24674 to the overall mean QLIKE difference but +0.00001145 to the mean squared-error difference. Absolute-Hurst-and-entropy Ridge had lower RMSE and QLIKE than conventional Ridge, with higher MAE. D5 P2 has higher RMSE and lower QLIKE than either P1 or P5. On P2 severe-underprediction origins its paired contribution to overall QLIKE versus P1 is −0.08784, while its pooled QLIKE difference is −0.07589. For D5 P4 versus P3, RMSE rises from 0.016477 to 0.016610 and QLIKE falls from 0.66478 to 0.64475. P4 severe-underprediction origins account for −0.01014 of the pooled QLIKE change. Direction and magnitude across the complementary strata show why fewer large relative variance errors can coincide with larger absolute-scale squared loss.

D4 controlled combined physics retains the archived pooled QLIKE of **893,101.949** under the frozen positive floor. Its single negative forecast was floored inside the high observable regime and outside the retrospective extreme subset. The official extreme-subset QLIKE is **29.619**, with zero floor hits there. The worst 5% of pooled QLIKE contributions account for 99.99986% of the total. The retrospective omit-one diagnostic yields 6.78574 and shows the sensitivity to the floor hit. Official comparisons retain that observation.

[Paired contributions and variance ratios](tradeoffs.csv) · [Trade-off figure](../../figures/robustness/loss_tradeoffs.pdf) · [Floor diagnostic](floor_failure.csv) · [Floor figure](../../figures/robustness/d4_floor_failure.pdf)

## Attribution mapping and numerical resolution

The 74.21% physics attribution belongs to independently tuned `D2/tuned/M10`. Its authoritative pooled RMSE is 0.0267580621 against 0.0163401790 for canonical `D1/MLP`, the D2 M1 reference. The increase is **63.7562%**. Controlled M10 has a different fitted configuration and RMSE **0.0236860375**, a **44.9558%** increase. The quoted 16.68% has no supporting entry in the archived D2 pooled score table and cannot currently be attributed to a legitimate D2 configuration. The tuned checkpoint IDs, archive hashes, registry and all 13 attribution-to-performance rows agree. A targeted correction to accepted D6-B outputs is unwarranted on this evidence.

Completeness checks compare the sum of attributions with the output difference. Coordinate convergence tests compare individual feature or time-step attributions at successive resolutions. The original 780 completeness passes and 13 coordinate flags remain recorded. Eleven flags are in forecast space and two are in P4 log-correction space. The 13 targeted reruns reproduced the original doubled-step discrepancies up to 0.000670 forecast units and 0.00994 log units. Between 2,048 and 4,096 steps the largest changes were 9.09×10⁻⁶ and 5.08×10⁻⁴, respectively. Replacing just those coordinates changed no fold leader or published median Spearman summary for the affected models. The largest change in one feature mean was 0.0581% of its fold attribution mass. The checks leave uncertainty for individual coordinates and at origins outside the targeted review.

Physics reliance coexists with weak forecasting in several fits. Absolute-Hurst XGBoost has 18.10% primary physics attribution and −3.56% matched pooled RMSE change. Tuned M10 has 74.21% and +63.76%. Tuned D4 L5 has 64.99% and +2.29%. For the MLP absolute-Hurst configuration, the median primary feature rank correlation across folds is 0.07. Seed and reference sensitivity are reported separately. TreeSHAP and Integrated Gradients use different reference constructions and remain separate, including dimensionless hybrid log-correction outputs. These are properties of the fitted forecasts and do not identify causal mechanisms or incremental forecasting value.

[Mapping and precision](mapping.csv) · [M10 scores](m10_resolution.csv) · [Targeted IG checks](ig_resolution.csv) · [Feature impact](ig_feature_impact.csv) · [Rank impact](ig_rank_impact.csv) · [Attribution stability](attribution_stability.csv) · [Fold-level attribution and losses](attribution_fold_context.csv) · [Attribution figure](../../figures/robustness/attribution_and_forecasting.pdf)

## Complexity and evidence limits

D2 used 576 candidate-fold evaluations and 3,240 original fits. D4 used 320 and 1,780. D5 used 32 and 240 along with eight documented deterministic solves. These are phase-wide experimental workloads. Parameter counts describe individual fitted architectures where a consistent count exists. Trees do not have a directly comparable dense parameter count. Runner memory in the workload registry is process memory, and missing measurements remain unavailable. D4 worker time includes Windows standby and cannot estimate awake training cost. Total search time and deployable inference time measure different tasks.

The results are conditional on one development chronology and archived fitted models. Retrospective extremes, sorted tail subsets and attribution rankings are descriptive. The final five targets lack a wholly internal return reconstruction. Exact target matches among the aligned forecasts confirm common evaluation outcomes without eliminating differences in historic training eligibility or search. No new statistical claims are made.

[Complexity table](complexity.csv) · [Historical workload](workload.csv) · [Complexity figure](../../figures/robustness/complexity_and_workload.pdf) · [Alignment receipt](alignment.csv) · [Methodology](../../../docs/d6c_methodology.md)

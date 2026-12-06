# Final implementation audit of the XGBoost physics phase

**5 December 2026 · development forecasts only · working tree based on 8d7334d**

The forecast results survived independent refits. Two related implementation errors affected inference. The original HAC and bootstrap calculations compressed a five-session hole inside fold 2. Both have been corrected. This report records the earlier failures as well as the final status. The consolidated numerical findings are in [the research-results summary](results.md).

| Check | Final status | Evidence |
|---|---|---|
| 1. Test exclusion | PASS | The model entry points load the development-only 2,990-row file, check dates and split labels, and fit on 2,502 train/validation rows. Archived predictions are now checked against the canonical scoring origins in the inference and diagnostic entry points. The last origin is 21 March 2023. The upstream split code reserves five subsequent sessions for target completion before the original test begins on 29 March. No original test data were opened for this audit. |
| 2. Equivalent features and observations | PASS | Compared the ten manifests to the original Ridge definitions. Counts are 8, 12, 10, 16, 12, 12, 10, 14, 16 and 24. The earlier Hurst/entropy development input and later combined input agree exactly on dates, targets and common feature values for all 2,502 matched rows. X10 orders Hurst and entropy columns differently between engines. Each replay used its original ordering. All configurations share the 1,008 scoring dates and fold IDs. |
| 3. Inner and outer purging | PASS | All eight boundaries have exactly five intervening trading sessions in the uncompressed development index. Outer training sizes are 1,489, 1,741, 1,993 and 2,245. Inner training sizes are 1,232, 1,484, 1,736 and 1,988. Inner validation and outer scoring each contain 252 origins per fold. |
| 4. Archived baseline reproduction | PASS | Refit the original fixed X0 and selected X1 separately in every fold. All 2,016 predictions match the archived floating-point values. Refit the matched Ridge configurations with archived alphas and original feature ordering, checking all 10,080 forecasts at absolute tolerance 2×10⁻¹⁴. |
| 5. Hyperparameter winners | PASS | Re-ranked the recorded grids by inner RMSE, depth, tree count and trial ID. Refit all 40 winners on inner training rows and reproduced their validation RMSE to absolute tolerance 10⁻¹⁴. Outer scores do not participate in selection. |
| 6. Equal tuning budgets | PASS | The archived X1 trials contribute 192 rows. X2–X10 contribute 1,728. Each of the 40 configuration-fold groups contains the same 48 candidate parameter combinations. The grid and base parameters match the archived configuration. |
| 7. Metrics and floor | PASS | RMSE and MAE use raw volatility predictions. Per-date QLIKE uses the ratio of realized variance to squared forecast volatility after applying the 10⁻⁶ forecast floor. Checked negative, zero, exactly-at-floor and above-floor forecasts. The three affected-forecast tables are empty. |
| 8. DM loss and HAC gaps | PASS after correction | Squared error, absolute error and variance QLIKE enter as paired XGBoost-minus-reference losses. The earlier HAC counted 24 December 2020 and 5 January 2021 as adjacent. Actual session distance is six. The correction uses trading-session distances, retains valid cross-fold pairs and uses the observed count for the mean. A separate dense Bartlett kernel calculation reproduced every statistic and two-sided asymptotic normal p-value. |
| 9. Multiple comparisons | PASS | 19 contrasts × 3 losses × 4 HAC bandwidths produce 228 tests in one family. Independently verified all adjusted values with statsmodels Holm adjustment. Minimum adjusted p = 0.100649. |
| 10. Paired moving-block bootstrap | PASS after correction | The earlier within-fold sampler could span the purge gap. Blocks now remain inside contiguous runs of 252, 200, 52, 252 and 252 trading sessions. Each run retains its original weight. Direct resampling by row index independently checked all 5,000 replicates at lengths 5, 20 and 60 against the cumulative-sum implementation. Predictions are paired and the square root is taken after pooling squared errors. At length 60, the 52-session run is retained intact. |
| 11. Fixed controls | PASS | All 40 fixed model-fold predictions were refitted with the archived X0 settings and matched exactly. Fixed-table X1 denotes the conventional feature set fitted with X0 parameters. It has RMSE 0.016413. |
| 12. Regimes | PASS | Independently computed all training-window terciles of past RV22 and training-target 95th percentiles and reconstructed every scoring membership. Low/medium/high contain 129/229/650 dates. The 140 retrospectively extreme observations overlap those groups. |
| 13. TreeSHAP | PASS | Reran native contributions and interactions for all 40 tuned model-fold pairs. Checked predictions against archives, contributions plus bias against predictions, all row sums against contributions and the full interaction matrix against its transpose. Absolute tolerance for the SHAP identities was 10⁻⁶. Each off-diagonal pair in the ranking represents one matrix entry. |
| 14. Figures, tables and text | PASS after correction | Regenerated the matched-performance, X10 importance/dependence and interaction plots from the scoring results. Updated the numerical summary and methods with corrected inference and the short-run limitation. The figures show predictive metrics and attributions; none plots the superseded inference. Prior DM and bootstrap tables are explicitly labeled before_gap_audit. |
| 15. Reproducibility | WARNING | The local environment reproduced the selected tuned and fixed forecasts, matched Ridge predictions, saved booster predictions, diagnostics and corrected inference. All 1,920 candidate records were inspected; the losing candidates were not retrained in this audit. The development input is Git-ignored. Reproduction from a clean checkout requires the same local data snapshot, which a later market-data download need not reproduce. |

## Effect of the correction

The missing forecast origins are 28–31 December 2020 and 4 January 2021. Calendar weekends and exchange holidays are not missing trading sessions. Only the inference axis and valid bootstrap blocks changed. The forecast dates, fitted models, point scores, model rankings, search budget and loss definitions stayed the same.

The largest absolute change in a raw DM p-value was 0.001198. No raw p-value crossed 0.05. For X3 versus X1 the lag-40 QLIKE p-value moved from 0.04524 to 0.04542. The adjusted p-value is 1.0. Of 171 pointwise percentile intervals, 11 changed zero coverage.

| Revised interval | Contrasts and nominal block length |
|---|---|
| Now includes zero | X1−R1 RMSE (5), X5−R5 RMSE (20) |
| Now entirely negative | X6−X1 QLIKE (60), X7−R7 QLIKE (60), X9−X1 QLIKE (20), X10−X1 QLIKE (60) |
| Now entirely positive | X7−R7 RMSE (60), X8−R8 MAE (60), X9−R9 MAE (20 and 60), X10−R10 QLIKE (20) |

R labels identify Ridge with the correspondingly numbered feature set. The complete old and new endpoints are in the two bootstrap tables. These are unadjusted pointwise intervals conditional on fitted forecasts. They do not establish family-wise significance. Stratifying at the actual gap preserves the observed segment weights; other bootstrap designs can give different intervals.

## Reproduction and repository disposition at audit acceptance

The following records the historical audit recommendation. The subsequent [integration proposal](integration.md) keeps detailed forecasts, boosters, feature values, memberships and dependence figures private. The before_gap_audit tables are superseded and retained only to document the correction.

The input SHA-256 is `7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29`. Use the local Python 3.14.6 environment with XGBoost 3.4.1, scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.4, pandas 3.0.6 and Matplotlib 3.11.2. The pinned packages are in requirements.txt. The methodology gives the execution order. The independent audit can also be run after the outputs exist with `.\.venv\Scripts\python.exe python/verify_xgboost_research.py`.

- **Include in a proposed research commit** the seven XGBoost training, validation, diagnostics and audit scripts, configuration JSON, forecast/trial/fold/score tables, corrected inference, results, methodology, audit and final figures. Retain the two pre-correction tables as labeled provenance. Keep the fixed and tuned baseline archives required by the scripts.
- **Generated model artifacts** comprise 36 UBJ boosters totaling 7,886,963 bytes. The largest, X2_fold1.ubj, is 349,520 bytes. No individual model is oversized. The compressed row-level SHAP file is approximately 1.84 MB, and the regime-membership table approximately 1.35 MB. Keep the boosters and detailed intermediate tables in a versioned research artifact bundle or deliberately include them with the results. A checkout that omits the boosters must rerun the ablation before model replay or TreeSHAP. The current ignore rule covers results/models, while these boosters are under results/tables.
- **Leave outside this phase commit** the pre-existing engine_inspection.txt, methodology_inspection.txt, python/inspect_pe_inputs.py, results/preliminary_scores.csv and results/preliminary_har_vs_naive.png. These are inspection aids or earlier preliminary outputs. Preserve them locally. The repository already excludes raw and processed market data, the virtual environment and Python caches.
- **Data handling** follows the repository's restriction on redistributing market data. Review redistribution rights for artifacts containing derived observations, particularly the SHAP feature-value and regime-membership tables, before public release.

No change was made to tracked Ridge results. Git showed untracked phase work and pre-existing untracked files, with no staged changes. No commit or push was made.


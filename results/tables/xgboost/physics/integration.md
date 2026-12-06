# Proposed GitHub integration

This is the approval list for the completed development phase on parent commit `8d7334d782a702d3311c1ddbe7e291f590f4cea9`. Paths below are repository-relative. Only README.md and .gitignore are changes to tracked files. All previous tracked Ridge results are outside this change.

The approval list contains 39 files totaling 666,588 bytes of uncompressed working-tree content. Git object compression and line-ending normalization can change the eventual transfer size.

## Exact proposed commit contents

### Repository configuration

- `.gitignore`

### Research source code

- `python/audit_xgboost_physics.py`
- `python/diagnose_xgboost_physics.py`
- `python/evaluate_xgboost_physics.py`
- `python/tune_xgboost.py`
- `python/validate_xgboost_physics.py`
- `python/verify_xgboost_research.py`
- `python/walk_forward_xgboost.py`

### Documentation and reproducibility manifest

- `README.md`
- `results/tables/xgboost/physics/audit.md`
- `results/tables/xgboost/physics/integration.md`
- `results/tables/xgboost/physics/methodology.md`
- `results/tables/xgboost/physics/reproducibility.json`
- `results/tables/xgboost/physics/results.md`

### Reproducible aggregate tables and experiment configurations

- `results/tables/xgboost/physics/bootstrap.csv`
- `results/tables/xgboost/physics/bootstrap_before_gap_audit.csv`
- `results/tables/xgboost/physics/dm.csv`
- `results/tables/xgboost/physics/dm_before_gap_audit.csv`
- `results/tables/xgboost/physics/features.json`
- `results/tables/xgboost/physics/fixed_scores.csv`
- `results/tables/xgboost/physics/folds.csv`
- `results/tables/xgboost/physics/matched_scores.csv`
- `results/tables/xgboost/physics/pooled.csv`
- `results/tables/xgboost/physics/regimes.csv`
- `results/tables/xgboost/physics/shap_importance.csv`
- `results/tables/xgboost/physics/shap_interactions.csv`
- `results/tables/xgboost/physics/shap_interactions_pooled.csv`
- `results/tables/xgboost/physics/trials.csv`
- `results/tables/xgboost/xgb_fixed_folds.csv`
- `results/tables/xgboost/xgb_fixed_parameters.json`
- `results/tables/xgboost/xgb_fixed_pooled.csv`
- `results/tables/xgboost/xgb_tuned_folds.csv`
- `results/tables/xgboost/xgb_tuned_parameters.json`
- `results/tables/xgboost/xgb_tuned_pooled.csv`
- `results/tables/xgboost/xgb_tuning_trials.csv`

### Aggregate figures

- `results/tables/xgboost/physics/matched_performance.pdf`
- `results/tables/xgboost/physics/matched_performance.png`
- `results/tables/xgboost/physics/x10_interactions.pdf`
- `results/tables/xgboost/physics/x10_interactions.png`

The canonical inference tables are `dm.csv` and `bootstrap.csv`. The two tables ending in `_before_gap_audit.csv` are superseded records of the original gap handling. Fold summaries, trial scores, parameter selections and aggregate attribution rankings contain no per-origin series. The two proposed figure pairs show matched aggregate performance and mean absolute pairwise interactions.

## Excluded from this proposal

### Previously untracked inspection and preliminary work

- `engine_inspection.txt`
- `methodology_inspection.txt`
- `python/inspect_pe_inputs.py`
- `results/preliminary_har_vs_naive.png`
- `results/preliminary_scores.csv`

The two text dumps and the PE inspection script are separate inspection aids. The preliminary CSV and PNG are an earlier result table and figure. All five files remain local.

### Potentially restricted market-data-derived artifacts

- `results/tables/xgboost/physics/fixed_floored.csv`
- `results/tables/xgboost/physics/fixed_predictions.csv`
- `results/tables/xgboost/physics/floored.csv`
- `results/tables/xgboost/physics/matched_floored.csv`
- `results/tables/xgboost/physics/predictions.csv`
- `results/tables/xgboost/physics/regime_observations.csv`
- `results/tables/xgboost/physics/shap_dependence.csv.gz`
- `results/tables/xgboost/physics/tails.csv`
- `results/tables/xgboost/physics/x10_attributions.pdf`
- `results/tables/xgboost/physics/x10_attributions.png`
- `results/tables/xgboost/xgb_fixed_predictions.csv`
- `results/tables/xgboost/xgb_tuned_predictions.csv`

Forecast archives pair dates with realized volatility. The three floored-forecast ledgers are currently header-only but can contain dated targets on regeneration. The tails table identifies individual forecast dates and errors. Detailed TreeSHAP rows and the X10 dependence scatter contain individual feature values. The regime observations include dates, targets and memberships. The integration proposal keeps all of these private while redistribution permission is unresolved. Raw and processed market snapshots under `data/raw/` and `data/processed/` remain private.

### Model artifacts

Under `results/tables/xgboost/physics/`, exclude every `X{2,3,4,5,6,7,8,9,10}_fold{1,2,3,4}.ubj` (all 36 combinations). They total 7,886,963 bytes, with a maximum of 349,520 bytes. Regenerate them in the third manifest stage. The local virtual environment and Python caches remain ignored.

## Final verification

The final verification script passed in the working tree and in an isolated replay. Starting with the tracked source and Ridge references, the seven proposed phase scripts and the two hash-verified development inputs, the replay regenerated the 1,920 tuning trials, 36 saved boosters, corrected inference and diagnostics. All regenerated CSV values matched exactly, including the compressed dependence table. Configuration JSON, booster files and PNG outputs matched byte for byte. The PDFs matched after excluding their creation timestamps. The separate scratch Ridge rebuild reproduced all seven emitted tables exactly. The documentation check matched all ten summary rows and corrected X3 intervals to the numeric tables.

Both replays used the existing pinned Windows environment. Dependency versions were checked against requirements.txt. A fresh installation of the interpreter and dependencies was not exercised. Neither replay loaded the raw archive or original test period.

## Reproducibility limits

Exact replay requires the two licensed private development snapshots identified by SHA-256 and the pinned software environment. The accepted audit independently retrained every winner and inspected the losing candidates' records. It did not independently retrain losing candidates. Bootstrap intervals are pointwise and conditional on the fitted forecasts. The 52-session segment is held intact at nominal block length 60. Historical pre-audit inference is archived; the current implementation produces the corrected tables.

Suggested commit message: `Add audited development-only Ridge and XGBoost physics forecasting results`

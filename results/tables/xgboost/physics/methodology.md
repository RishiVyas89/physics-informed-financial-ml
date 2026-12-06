# Nonlinear physics ablation on development observations

## Forecast question

Does adding rolling Hurst, permutation entropy or diffusion-scaling estimates improve five-trading-day realized-volatility predictions on the same S&P 500 forecast origins? Each comparison holds scoring dates and realized targets fixed. These are repeated analyses of the development sample. The original test period was previously evaluated for Hurst and is excluded here.

## Clean-checkout reproduction on Windows

Use the integration revision containing the phase scripts. The source commit in [the reproducibility manifest](reproducibility.json) identifies the tracked parent of the accepted work. Checking out that parent alone omits the seven new scripts. The manifest records input hashes, shapes, package versions, seeds, predictor definitions and ordering, the frozen search and the command sequence.

1. In a clean checkout, start PowerShell at the repository root. Use 64-bit CPython 3.14.6. Create the project environment with `py -3.14 -m venv .venv`, confirm `.\.venv\Scripts\python.exe --version` and install the pinned dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. An approved private wheelhouse can supply the same versions offline.
2. Restore **only the two development CSVs** listed under `private_required_inputs` in the manifest to the exact repository-relative paths shown. The 2,990 × 28 file drives modeling. The 2,990 × 24 file verifies the earlier Ridge feature values. The existing tracked Ridge fold and forecast tables under `results/tables/physics_combined` and `results/tables/diffusion_combined` provide the archived references. Leave those tables in place.
3. Run the block below in the same PowerShell. It verifies both byte hashes, uses the local interpreter, and stops on any failed stage. The first two stages regenerate the private conventional X0 and tuned X1 forecasts. The third reruns the frozen grids and saves the 36 X2–X10 outer-fold boosters under `results/tables/xgboost/physics`. Diagnostics refit X1 from its recorded parameters. No saved booster or XGBoost forecast archive is required to start.

```powershell
$manifest = Get-Content -Raw results/tables/xgboost/physics/reproducibility.json | ConvertFrom-Json
foreach ($entry in $manifest.private_required_inputs.PSObject.Properties) {
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $entry.Name).Hash -ne $entry.Value.sha256) {
        throw "Development snapshot mismatch: $($entry.Name)"
    }
}
foreach ($script in @(
    'walk_forward_xgboost', 'tune_xgboost', 'evaluate_xgboost_physics',
    'audit_xgboost_physics', 'validate_xgboost_physics',
    'diagnose_xgboost_physics', 'verify_xgboost_research'
)) {
    & .\.venv\Scripts\python.exe "python/$script.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed: $script" }
}
```

This workflow uses the archived Ridge results and independently refits their matched configurations during final verification. It regenerates the corrected inference tables and figures. The two `*_before_gap_audit.csv` tables are historical records of the superseded implementation and are preserved as supplied. The original test period remains excluded from further development. It was previously evaluated for Hurst alone in the physics phase. The repository's older baseline and holdout workflows are outside this reproduction sequence.

### Rebuilding the Ridge ablations

For a fresh Ridge search, use a separate scratch copy of the integration checkout with the same two private development inputs and the tracked PE forecast reference at `results/tables/pe_walk_forward_predictions.csv`. Run `python/evaluate_physics_combined.py` and then `python/evaluate_diffusion_combined.py` with the project interpreter, each in its own process. Both scripts write to the scratch copy's Ridge result paths. Compare the resulting fold, pooled and prediction CSVs to the accepted archives. The main workflow above reads those archives without rewriting them.

### Private snapshot preservation

Subject to the applicable provider and institutional terms, retain an immutable copy of the exact raw acquisition and processed files in approved, access-controlled private storage. Preserve the original bytes, filenames, acquisition date, provider, symbol, field choices, transformation revision and checksums alongside the applicable license and access conditions. Keep a second authorized backup where permitted. Record hashes of any full-period files in that private catalog during archival. The two public development-input hashes allow an authorized researcher to verify a restore. The rerun uses only the development snapshots. A new vendor download can incorporate revisions and cannot be assumed to reproduce these hashes.

Keep raw and processed data, dated forecast/target pairs, feature-value SHAP rows, daily regime memberships, detailed extreme-error records and dependence scatterplots in private storage pending explicit redistribution permission. Keep saved boosters with private artifacts or regenerate them from the frozen inputs. The public proposal contains aggregate analyses. Existing tracked Ridge archives predate this proposal; their public redistribution rights remain a separate review item for the repository owner.

### Audit scope

The accepted audit inspected all 1,920 candidate records and independently refit all 40 winning inner configurations. **Losing candidates were not independently retrained during that final audit.** A later clean replay of the same search tests deterministic regeneration and does not constitute independent verification of the tuning implementation.

The development input contains 2,990 rows. Restricting to train and validation labels and requiring finite values for the target and all 24 predictors leaves 2,502 rows. The expanding windows score four consecutive 252-observation blocks. Five matched observations separate each fit from its evaluation block, both for inner selection and outer scoring. The inner validation block is the final 252 observations in the outer training window. Scoring ends on 21 March 2023.

## Models

Every model uses eight conventional predictors. The feature manifest gives the ordered input columns. X2/X3 add all/absolute Hurst, X4/X5 all/absolute permutation entropy, and X6/X7 all/raw diffusion. X8 combines absolute Hurst and absolute permutation entropy. X9 adds raw diffusion to X8. X10 includes all 24 predictors.

X1 uses the archived tuned baseline forecasts. Each additional model selects among the same 48 configurations per fold by minimum inner RMSE. Ties favor smaller depth, then fewer trees, then earlier trial order. The selected model is refit on the complete outer training window. The tuning tables record all inner scores and winners. Seed 42, CPU histogram trees, row/column subsampling of 0.8 and the remaining base settings come from the conventional training utility.

A second experiment fixes the existing X0 settings across every fold and feature set. These include 200 trees, depth 3, learning rate 0.03, minimum child weight 5 and L2 regularization 1. The conventional control reuses X0 forecasts. The fixed and tuned experiments answer different questions because per-feature-set tuning can change the selected tree complexity.

## Scores and uncertainty

RMSE and MAE use raw volatility forecasts. For QLIKE, let r be realized volatility squared divided by squared forecast volatility after flooring the forecast at 0.000001. Per-origin loss is r − log(r) − 1. Pooled metrics give equal weight to each forecast origin. The floored-forecast tables retain the affected dates and raw values.

There are 19 paired contrasts: nine tuned physics models against X1 and ten tuned models against Ridge with the same feature set. The difference is always XGBoost minus the named reference. DM uses squared error for RMSE, absolute error for MAE and daily variance QLIKE. The existing project implementation uses an asymptotic two-sided normal reference and Bartlett HAC estimates on the chronological pooled loss differentials. Lag distances use the development trading-session index, including the five unscored purge sessions. Only observed forecast pairs contribute to covariance. Adjacent sessions across ordinary fold boundaries remain eligible. Lags 4, 10, 20 and 40 probe sensitivity beyond the overlapping target horizon. Holm adjustment controls family-wise error over all 228 DM tests together.

For each contrast and block length (5, 20, 60), 5,000 moving-block replicates sample overlapping contiguous blocks with replacement within each contiguous run of each scoring fold. Run lengths are 252, 200, 52, 252 and 252. Each run retains its original size, truncating its final sampled block. At nominal length 60, the complete 52-session run is retained once per replicate and contributes no within-run resampling variability. The same sampled origins apply to both models and all losses. The percentile intervals describe differences in pooled RMSE, MAE and mean QLIKE. These intervals are pointwise. Sampling predictions conditional on fitted models omits uncertainty from fitting, feature design and model selection.

## Regimes, tails and explanations

Low, medium and high regimes use each outer training window's terciles of trailing 22-day realized volatility. An additional descriptive extreme subset uses scoring targets at or above the outer training target's 95th percentile. Extreme membership is available retrospectively. The tails table records upper quantiles of absolute error and underprediction and identifies the largest absolute miss.

Native XGBoost TreeSHAP uses the tuned outer-fold model and its 252 scoring rows. X1 is reconstructed from the archived winning settings and checked against saved forecasts. Other models are loaded from the saved refits. The script verifies prediction reconstruction and that each interaction row sums to its feature contribution. Importance is the mean absolute contribution on the forecast-volatility scale. Dependence rows retain the observed feature value, date, fold, bias and signed contribution. Each reported off-diagonal interaction is one symmetric matrix entry. Fold interaction means receive equal weight because folds have equal sizes. Attributions describe how these fitted trees allocate predictions among correlated inputs. They do not establish a causal market mechanism.

# D4-A temporal physics ablation design

Use the [candidate protocol](../python/deep_learning/d4_protocol.json) with the four original D3 walk-forward partitions and five intervening exchange sessions. The development target is five-session forward realized volatility in decimal-return units without annualization. Its final five labels retain the historical reconstruction limitation. [Design findings](../results/tables/deep_learning/d4_design_report.md)

## Inputs and chronology

The feature names below give the exact order within each block.

| Block | Columns |
|---|---|
| Conventional | r, r_lag1, r_lag2, abs_r, RV5_past, RV22_past, sigma20, M10 |
| Hurst | hurst_r_252, hurst_r_504, hurst_abs_r_252, hurst_abs_r_504 |
| Permutation entropy | pe_r_252_m3, pe_r_252_m4, pe_r_504_m3, pe_r_504_m4, pe_abs_r_252_m3, pe_abs_r_252_m4, pe_abs_r_504_m3, pe_abs_r_504_m4 |
| Diffusion | diff_raw_252, diff_raw_504, diff_centered_252, diff_centered_504 |

L1 uses conventional alone. L2, L3 and L4 append Hurst, entropy and diffusion respectively. L5 concatenates conventional, entropy, Hurst and diffusion in that order, matching D2 M10. Selection of these complete families preceded any D4 forecast. The verified mappings are D2 M1/M2/M4/M6/M10.

Verify the development SHA-256 before parsing. Index the full 2,990-row snapshot by the D3 historical session calendar. Apply the inherited folds to 2,502 eligible historical labels, then check each five- or twenty-session predictor window ending at its origin. Record insufficient history, a session discontinuity or a nonfinite required predictor in that priority order. Missing features outside a configuration do not disqualify its individual window. Use the intersection of all ten eligible sets within each existing partition. Verified memberships are private. A window can contain predictors from otherwise unsupervised or purged rows. Training targets are drawn only from the common supervised training origins.

For each inner or outer training partition, fit one StandardScaler per feature configuration on the union of distinct historical sessions appearing in both common training window lengths. Use those training moments for the corresponding validation or scoring windows. Scale targets by the mean of eligible supervised training labels. The conventional columns yield consistent scaling across all five configurations.

## Proposed D4-B execution

Retune L1 on the common population. Use the sixteen ordered D3 configurations (length 5/20, hidden size 8/16, learning rate .001/.0003, decay .0001/.01), with decay varying fastest. Use seeds 42, 123, 2026, 31415 and 27182. For L1 and policy A L2–L5 fit five independently initialized models per candidate and fold. Minimize scaled-target MSE using the frozen D3 AdamW settings, batch size 64 and separate seeded shuffle generator. Keep partial batches, zero initial recurrent state for each window, earliest strictly lowest validation RMSE per seed, patience 20 and at most 200 epochs. Select by five-seed arithmetic mean forecast RMSE in original units, then fewer parameters and lower grid ID. Refit from scratch for each selected seed-specific epoch budget.

For policy B, inherit the matched L1 winner and its five epoch budgets separately in each fold. Initialize and train each augmented model afresh on common outer training origins. Wider inputs change parameter count and the geometry of initialization. This design measures performance under a shared training policy and cannot isolate a causal feature effect at fixed model capacity.

Use the D3 private SQLite transaction, single-writer lock, payload digest, record verification and fingerprint checks. D4-B must include group and policy in keys and bind ordered columns, common maps, protocol, input, sources, environment and matched baseline selections to the run. A cached record requires forecast reload, scaler, history, key, step and epoch checks before skipping. D4-A exercised the underlying storage and reload on synthetic checkpoints only.

## Evaluation and audit

The four primary contrasts are tuned L2–L5 minus the newly tuned L1. Report raw RMSE/MAE, variance QLIKE (1e-6 prediction floor for QLIKE only), negative/floor counts, ensemble and seed scores and dispersion. Test paired SE, AE and QLIKE losses with actual-session Bartlett HAC lags 4, 10, 20 and 40. Apply one Holm correction over 48 DM tests. Construct 36 pointwise, fitted-forecast-conditional bootstrap intervals with 5,000 paired draws, seed 42 and block lengths 5, 20 and 60. Blocks stay within contiguous scoring segments and folds. Use outer-training lagged-volatility terciles for regimes and its target 95th percentile for retrospective extreme diagnostics. Controlled comparisons are descriptive. All inference concerns repeatedly used development folds.

For each of the five feature groups compare forecast metrics on verified identical dates, folds and targets with corresponding Ridge E0/E1 All Hurst/E2 All PE/E4 All Diffusion/E5 All Physics labels as indexed by the historical RIDGE list, tuned XGBoost X1/X2/X4/X6/X10 and tuned MLP M1/M2/M4/M6/M10. Verify inputs before scoring. Historical models used the larger training partitions; aligned scoring alone supports only descriptive cross-family comparisons. The primary incremental physics claim requires the newly matched L1.

Before results, designate slots (fold, group, seed, fixed augmented inner grid ID): (1,L2,42,1), (2,L3,123,5), (3,L4,2026,9), (4,L5,31415,13), (4,L2,27182,16). Each slot replays the fixed augmented inner, selected augmented inner if distinct, both augmented outer policies, and selected matched L1 inner and outer. This is 25–30 unique fits. Execute slot one in a clean independently provisioned environment with regenerated maps. The fixed IDs span both lengths and widths. Verify all 1,780 records, independently rank all 320 candidate-fold ensembles, validate every selected and inherited epoch, reload all 180 final models and recalculate all metrics and inference. Check HAC with dense kernels and bootstrap with direct paired index draws. Same-code deterministic replay and independent mathematical checks address different failure modes.

## Running the design checks

From the parent checkout, use the existing .venv-dl CPU interpreter and authorized private references. Set PYTHONHASHSEED=42, OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 in PowerShell. Run python/deep_learning/verify_d4_design.py, test_d4.py and benchmark_d4.py in order. Only the eligibility verifier reads financial data and archives. The benchmark and replay use synthetic data. No financial training entry point was added.

# D6-A registry methods

The parent is `fb1c48188e0e8d1056f93f70d9317404921ab114`. D6-A operates on the approved development snapshot through 21 March 2023 and existing development forecast archives. It reads committed aggregate tables for the historical holdout. The original raw, full-period and holdout forecast files are outside the input set. The snapshot must match SHA-256 `7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29` before parsing.

## Identity and alignment

Each development registry ID represents a feature configuration and evaluation policy across four folds. The per-fold candidates and five seed members are constituents of that procedure. A copied forecast is assigned its canonical ID only after checking its values or verifying its archived reference identity and scores. For example, D2 M1 and D5 P0 reuse D1's MLP. D3 LSTM and D4 matched L1 have different IDs. The earlier Hurst walk-forward script printed results and lacks a verified development forecast mapping; its four identifiable configurations remain outside all aligned rankings. Its published absolute-Hurst RMSE (0.014537) therefore stays distinct from the later feature-matched Ridge score (about 0.014529). Original single-split and Hurst-only holdout rows are also separate.

The model registry preserves ordered feature lists. The augmentation matrix matches families by feature-set membership because archived neural and classical protocols sometimes order the same features differently. Each matrix denominator matches the model family and policy. Missing cells identify unevaluated combinations. “All physics” in the early E3 experiment means Hurst plus entropy; E5 all physics adds diffusion. “Absolute physics” means both absolute-return Hurst and absolute-return permutation entropy; a raw or centered diffusion suffix identifies an additional displacement descriptor.

The master scores preserve source metrics when present. The generator recalculates every aligned fold and pooled forecast using raw RMSE and MAE, and variance QLIKE = mean(q − log q − 1), q = (target / max(prediction, 10⁻⁶))². The positive floor applies solely to QLIKE. Scores missing from otherwise available development archives are calculated from the aligned forecast vector and marked by the recorded-metrics field. Every fold has 252 forecasts. Pooled RMSE uses all squared errors before taking a square root. Seed dispersion is the mean across origins of the sample SD of raw seed forecasts. Original score-source rows contain no newly estimated performance. A blank means the statistic was unavailable, inapplicable or unreported; a measured zero remains zero. For historical unadjusted tests, rejection based on an adjusted p-value is undefined.

Date and fold alignment must be exact. The verifier also compares stored session positions wherever available; where a forecast table lacks them, its exact dates map to canonical session ordinals. Targets allow 5 × 10⁻¹⁶ absolute tolerance for historical CSV parser differences. Alias forecasts allow 2 × 10⁻¹⁴. Aggregate comparisons use relative tolerance 10⁻¹⁰ and absolute tolerance 2 × 10⁻¹⁴. Older Ridge significance and bootstrap methods retain their original row-lag and fold conventions. Superseded pre-gap-audit XGBoost tables are excluded. The verification checks the archived Holm values within their original families; it creates no inferential family or new financial test.

## Reproduction

Use the original Windows .venv-dl CPU environment and the restored private D0–D5 development forecasts, preserving archived working-tree byte conventions. The verification needs both local environment inventories and the private D5 integration manifest. The original research runbooks specify how to restore those licensed inputs. [D5 restoration](d5_integration.md) · [D4 historical inputs](d4_integration.md)

From the repository root run the following in PowerShell. The first command after environment setup generates only aggregate tables and vector figures. The verifier checks integrity and starts a second interpreter from an empty temporary working directory with a separate output root; it compares every generated CSV, PDF and manifest byte for byte. This is an isolated output regeneration using the same checked source and authorized inputs. It does not reinstall dependencies or replay financial fits.

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv-dl/Scripts/python.exe python/deep_learning/consolidate_d6.py
.venv-dl/Scripts/python.exe python/deep_learning/verify_d6.py
```

The reproducibility JSON hashes generated machine-readable tables and figures. The synthesis report and this methods document are authored text. Historical audits provide model reload evidence. D6-A checks database schemas/counts and opens one saved booster and one weights-only D1 container. No observation-level output leaves the private directories.

## Limits on proposed D6-B work

Start with exact coefficient contributions where saved parameters exist and exact variance-space decomposition for D5 P2. Distinguish structural attribution from the neural log correction. Reuse archived TreeSHAP outputs before considering any new computations. Document the training-only background sample, feature order, fold and session map. Marginal perturbation can generate implausible combinations of rolling measures; conditional attribution would answer a different question. Group signed/absolute descriptors and overlapping windows explicitly. For sequence models, distinguish lag-specific attribution from sums over lags. Report individual-seed explanations before any ensemble average, taking special care with nonlinear summaries. These methods describe fitted predictors. They cannot identify causal physical mechanisms.

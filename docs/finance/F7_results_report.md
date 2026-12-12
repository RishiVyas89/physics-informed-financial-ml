# F7: joint descriptive results, finance stream and D0–D6

Researcher 2. Run 12 Dec 2026 on `research/financial-econometrics` under [F7_plan.md](F7_plan.md) and its §0 amendments (Researcher 1, 21:41 IST). The plan was committed at 8123f78 before any F7 number was computed.

**Scope.**
- Descriptive only. No training, refitting, forecasting or inference, and no new p-values.
- Archived test results are quoted only inside their original families.
- No holdout access. Original-test data such as `results/predictions/test_predictions.csv` were not opened.
- Every table says whether a value is an **archived aggregate** or a **newly computed per-origin statistic**.

Scripts:
- [verify_f7_membership.py](../../python/finance/verify_f7_membership.py) checks regime membership;
- [run_f7.py](../../python/finance/run_f7.py) builds the tables;
- [make_f7_figures.py](../../python/finance/make_f7_figures.py) draws the figures from aggregate tables only.

Outputs, all aggregate with no dates: `results/tables/finance/f7_{leaderboard, folds, regimes, physics_evidence}.csv`, `f7_results.json`, `f7_membership_verification.json` and `results/figures/finance/f7_*`.

## 1. Inputs and integrity

| Input | Check | Result |
|---|---|---|
| Snapshot | SHA-256 before parsing | `7b85f7ac…c37c29` ✓ |
| Private D2–D5 supplement (Researcher 1) | every file against `SHA256_MANIFEST.csv`, historical = current digest | 7/7 ✓. D3 and D4 also match the committed `d3`/`d4_reproducibility.json` |
| D2 / D5 archives | previously missing digests | `10a3142f…19bf596` / `62994f3c…078bc07f` (inventory §2) |
| XGBoost physics archives (tuned, fixed) | digest in committed `d3_reproducibility.json` | ✓. They were restored with the F0 handoff, so they are not missing |
| Ridge E0–E5 | tracked per-origin prediction files | targets bitwise equal to the snapshot. Configurations duplicated across files agree exactly |
| Aliases | D2 M1 (tuned and controlled) and D5 P0 vs canonical D1/MLP | agree to 1e-15; not counted twice |
| Supplied `regime_thresholds.csv` | vs the committed file | identical to the committed blob (`7049cd55…`). The working copy differs only by CRLF line endings. Not overwritten |

**Score reproduction**, using the tolerances documented in plan §7:

| Comparison | Tolerance | Worst deviation |
|---|---|---|
| Finance ledgers vs `f2`–`f4_results.json` (same environment) | ≤ 1e-12 absolute | 1.1e-16 |
| 71 ML configurations recomputed per origin (Python 3.13.3) vs `master_scores.csv` (Researcher 1's environment) | ≤ 1e-12 + 1e-9·\|ref\| | 1.2e-14 relative. Negative-forecast and floor counts exact |
| ML per-regime statistics vs `robustness/regimes.csv` | same, with counts exact | 2.0e-14 relative. n, severe-under, floor and negative counts exact |
| ML worst-5% squared-error share vs `robustness/error_concentration.csv` | same | 5.6e-17 |

**Regime-table coverage.** `robustness/regimes.csv` holds all 71 configurations in each of the 4 regimes, with n = 129 / 224 / 655 / 140 throughout.

## 2. Independent per-origin regime-membership verification

The two kinds of check are kept separate:

**A. Reconstruction from the snapshot.** Memberships are recomputed with the audited folds under two rules:
- **D4 rule** (outer training after `iloc[19:]`): 129 / 224 / 655 / 140. Thresholds equal the committed D6-C table to 7.6e-17, and the labels equal the F6 labels at all 1,008 origins.
- **D5 rule** (full eligible outer training): 129 / 229 / 650 / 140. Thresholds equal the D5-rule values in Researcher 1's supplement `verification.json`.

The two rules disagree at **5 origins, all high → medium**. The extreme flags are identical.

**B. Direct agreement with archived labels.** Each private archive embeds the original per-origin membership labels:

| Archive | Series | Labels identical across series | Rule matched | Regime agreement | Extreme agreement | Agreement with the other rule |
|---|---|---|---|---|---|---|
| D2 | 20 (incl. 2 M1 aliases) | ✓ | D5 rule | 1008/1008 | 1008/1008 | 1003/1008 |
| D3 | 1 | ✓ | D5 rule | 1008/1008 | 1008/1008 | 1003/1008 |
| D4 | 9 | ✓ | D4 rule | 1008/1008 | 1008/1008 | 1003/1008 |
| D5 | 6 | ✓ | D5 rule | 1008/1008 | 1008/1008 | 1003/1008 |

**Reading.**
- The archived labels are exactly what the documented rules give.
- **D2, D3 and D5 used the D5 rule; D4 and D6-C used the D4 rule.** All joint F6/F7 regime tables use the D4/D6-C assignment.
- Switching to the D5 rule changes a regime QLIKE by at most 18%. That maximum is D4/controlled/L4 in the medium regime (2.76 → 3.25), because 5 high-volatility origins move into a 224-origin cell. Leader statements in §4 hold under both rules.

**Accepted as documented (Researcher 1's 22:19 IST review (12 Dec 2026)).** The two historical regime rules, their 5 differing origins and the maximum 18% regime-QLIKE sensitivity are accepted as documented. The absence of a separate historical membership reference stays an explicit limitation. It is not a merge blocker.

**Still missing (explicit limitation):**
- Independent historical membership references outside the forecast archives, such as dated D6-C membership records. Check B compares with labels embedded in the archives: these are the original per-origin records, but they are not a second, independent source.
- Ridge E1–E5 and XGBoost have no embedded labels. Their regime statistics are verified only by recomputation with the reconstructed D4 labels against `robustness/regimes.csv` (§1). That reproduction is exact for all 71 configurations.

## 3. Joint five-session volatility leaderboard (1,008 origins; 91 configurations)

These are official pooled values. ML values are archived aggregates; finance values come from the ledgers with the primary mapping and M window. Ranks are out of 91 (full table: `f7_leaderboard.csv`). The 22-member panel:

| Model | Stream | RMSE | MAE | QLIKE | Ranks R / M / Q | Severe under | Worst-5% share of SE |
|---|---|---|---|---|---|---|---|
| GX-ALL (exploratory) | finance | 0.014178 | 0.009179 | 0.4461 | 4 / 50 / 2 | 31 | 0.62 |
| GX-H | finance | 0.014199 | 0.009072 | 0.4631 | 5 / 42 / 4 | 45 | 0.62 |
| A1 GARCH-t | finance | 0.014397 | 0.009235 | 0.4671 | 11 / 51 / 6 | 40 | 0.61 |
| **B4 GARCH(1,1)-N** | finance | **0.014131** | 0.008752 | 0.4795 | **1** / 19 / 9 | 49 | 0.64 |
| GX-RV | finance | 0.014229 | 0.008842 | 0.4862 | 7 / 22 / 10 | 51 | 0.63 |
| Ridge/E5 All Physics | ML | 0.015666 | 0.009461 | 0.4914 | 34 / 58 / 12 | 37 | 0.67 |
| B2 EWMA 0.94 | finance | 0.016723 | 0.010545 | 0.5319 | 51 / 72 / 14 | 43 | 0.62 |
| D5/P2 multiscale baseline | ML | 0.016055 | 0.009856 | 0.5411 | 38 / 66 / 17 | 52 | 0.65 |
| Ridge/E3 Absolute Physics | ML | 0.014384 | 0.008490 | 0.5672 | 10 / 10 / 23 | 63 | 0.69 |
| F3 selected | finance | 0.015928 | 0.009028 | 0.5833 | 36 / 38 / 26 | 49 | 0.71 |
| XGB/tuned/X3 | ML | 0.015852 | 0.008660 | 0.5869 | 35 / 18 / 27 | 58 | 0.74 |
| D5/P5 | ML | 0.014869 | 0.008391 | 0.6164 | 24 / 5 / 35 | 63 | 0.71 |
| D5/P4 | ML | 0.016610 | 0.009065 | 0.6448 | 46 / 41 / 38 | 76 | 0.73 |
| D1/MLP | ML | 0.016340 | 0.009127 | 0.6536 | 39 / 45 / 40 | 76 | 0.70 |
| A4 EGARCH-N | finance | 0.015409 | 0.008865 | 0.6631 | 32 / 24 / 44 | 52 | 0.70 |
| D2/tuned/M10 | ML | 0.026758 | 0.018474 | 0.7418 | 91 / 91 / 65 | 19 | 0.39 |
| XGB/tuned/X1 | ML | 0.016437 | 0.008622 | 0.7493 | 41 / 15 / 67 | 75 | 0.75 |
| **Ridge/E0 Conventional** | ML | 0.014593 | **0.008342** | 0.8399 | 18 / **1** / 78 | 77 | 0.70 |
| D3/LSTM | ML | 0.017407 | 0.008965 | 0.8568 | 67 / 35 / 79 | 77 | 0.77 |
| D4/tuned/L1 | ML | 0.018481 | 0.009339 | 1.0942 | 71 / 54 / 82 | 101 | 0.78 |
| D4/tuned/L5 | ML | 0.018905 | 0.010496 | 1.1842 | 73 / 70 / 84 | 141 | 0.74 |
| D4/controlled/L5 | ML | 0.021876 | 0.012197 | **893,101.949** | 86 / 79 / 91 | 243 | 0.73 |

**Leaders over all 91 configurations:**
- RMSE: B4 0.014131, GX-D 0.014136, GX-ALL-noD 0.014153.
- MAE: Ridge/E0 0.008342, Ridge/E4 Centered Diffusion 0.008347, Ridge/E4 Raw Diffusion 0.008374.
- QLIKE: GX-ALL-noD 0.4456, GX-ALL 0.4461, GX-ALL-noH 0.4527.

The leading ML QLIKE is Ridge/E5 All Physics at rank 12.

**Negative forecasts and the floor.** D4/controlled/L5 has one raw negative forecast. It is kept for RMSE and MAE, and floored at 1e-6 for QLIKE, so the official pooled QLIKE of 893,101.949 is retained. No other configuration of the 91 has a negative forecast or a floor hit.

**Reading.**
- Every loss has a different leader. Variance-mapped GARCH forecasts lead RMSE and QLIKE; squared-error ML forecasts lead MAE.
- These are loss-specific descriptive rankings, minima over many configurations with selection bias, and they mix forecast skill with the mapping differences (§6).

**Per-fold leaders (any loss).**
- Fold 1 (pre-2020) is led on all three losses by A3 GJR-t.
- Fold 2 (2020): QLIKE is led by GX-ALL-noD; RMSE and MAE by XGB/fixed/X4.
- Folds 3–4 are led by fixed XGBoost and D4/tuned/L3 configurations.

Leadership is fold-specific (`f7_folds.csv`).

## 4. Regimes (D4/D6-C labels; observable and retrospective kept apart)

| Subset (n) | QLIKE leader, all 91 | Finance best | ML best | MAE leader, all 91 |
|---|---|---|---|---|
| low (129) | D2/controlled/M10 0.405 | A4 EGARCH-N 0.478 | D2/controlled/M10 0.405 | D4/controlled/L2 0.00478 |
| medium (224) | GX-ALL-noD 0.527 | GX-ALL-noD | D2/controlled/M3 0.625 | XGB/tuned/X6 0.00605 |
| high (655) | GX-ALL 0.387 | GX-ALL | Ridge/E5 Absolute + Raw 0.421 | Ridge/E4 All Diffusion 0.00964 |
| extreme, retrospective (140) | GX-ALL 1.046 | GX-ALL | D2/controlled/M9 1.059 | GX-ALL-noH 0.02152 |
| other, retrospective (868) | XGB/fixed/X10 0.271 | A4 EGARCH-N 0.297 | XGB/fixed/X10 0.271 | D3/LSTM 0.00536 |

- **Stress concentration.** The worst 5% of origins carry 61–71% of squared error for the finance models, and 39–78% for ML (highest: D4/tuned/L1 and L2, 78%).
- **Under-prediction in the extreme subset.** Every finance model under-predicts there (forecast/target ratio 0.45–0.83). The ML ratios range from 0.38 to 1.06 (median 0.64). Eight D2 physics-MLP configurations reach ≥ 0.90, and D2/tuned/M10 over-predicts (1.06). These same configurations have the worst pooled RMSE and MAE: they forecast high everywhere, not specifically in stress.
- **Severe under-prediction** (forecast < ½ realised):
  - For finance models, a median of 81% (range 57–100%) of severe misses fall in the extreme subset, with a median of 9 outside it.
  - For ML, the median is 67% (range 37–90%), with a median of 24 outside it.
  - Severe misses outside the retrospective extreme subset are not necessarily in the observable calm regime (F6 correction).
- **D5-rule sensitivity.** The leaders in this table are unchanged under the D5 rule, which moves 5 high origins to medium (§2).

## 5. D5: the key physics-guided structural model (P3 as the matched comparator)

| D5 | RMSE | MAE | QLIKE | Ranks R / M / Q | QLIKE low / medium / high / extreme |
|---|---|---|---|---|---|
| P1 positive MLP | 0.014872 | 0.008395 | 0.6169 | 25 / 6 / 36 | – |
| P2 multiscale baseline | 0.016055 | 0.009856 | 0.5411 | 38 / 66 / 17 | 0.502 / 0.651 / 0.511 / 1.715 |
| **P3 unregularised hybrid (comparator)** | 0.016477 | 0.009133 | 0.6648 | 42 / 46 / 45 | 0.575 / 0.829 / 0.626 / 2.626 |
| **P4 structurally regularised hybrid** | 0.016610 | 0.009065 | 0.6448 | 46 / 41 / 38 | 0.573 / 0.820 / 0.599 / 2.550 |
| P5 generically regularised positive MLP | 0.014869 | 0.008391 | 0.6164 | 24 / 5 / 35 | 0.574 / 0.977 / 0.501 / 2.509 |

**P4 vs P3** (archived D5 family, 48 tests, d = loss(P4) − loss(P3)):
- QLIKE: −0.0200. Holm p is 2.9e-7, 4.4e-6, 9.3e-5 and 1.9e-3 at HAC lags 4/10/20/40, so it rejects at every bandwidth.
- Squared error: +4.4e-6, Holm p = 1.
- Absolute error: −6.8e-5, Holm p = 1.

The structural-regularisation benefit is a QLIKE benefit against the matched unregularised hybrid. P4 is lower than P3 in all four regimes, and RMSE worsens by 0.81%. The only other D5 rejection is P4 vs P2 on absolute error at lag 40 (Holm p 0.027).

Against wider comparators, P5 (generic regularisation) is numerically lower than P4 on all three pooled losses, and P2 has the lowest D5 QLIKE. Against the finance benchmark, B4 is lower than every D5 configuration on RMSE and QLIKE. P1 and P5 have lower MAE than B4. No family tests D5 against GARCH, so these are descriptive only.

P2 is the closest ML analogue of GARCH: an intercept plus non-negative daily, weekly and monthly variance terms, mapped by a square root. Its archived fitted variance shares are 46.72% weekly, 38.29% intercept, 9.86% daily and 5.13% monthly ([d6d_scientific_synthesis.md](../d6d_scientific_synthesis.md)). These are shares of a fitted variance predictor, not separate physical processes.

## 6. Physics-descriptor evidence across model classes

Matched augmentations are counted against their own baselines from `f7_physics_evidence.csv`. ML rows are archived; F4 rows are new and computed against B4. "Lower" counts the evaluated augmentations whose pooled loss fell. **Only rows with status `evaluated` are counted.** The matrix's 46 `not evaluated` category entries stay in the CSV as coverage information. They are not configurations, and the earlier version of this table wrongly counted them as such (corrected after Researcher 1's 22:19 IST review (12 Dec 2026)).

| Family / policy | Evaluated augmentations | Not evaluated (coverage only) | Lower QLIKE | Lower RMSE | Lower MAE | Original-family Holm result |
|---|---|---|---|---|---|---|
| Ridge (tuned) | 15 | 0 | 14 | 5 | 0 | exploratory DM only (no family) |
| XGBoost tuned | 9 | 6 | 8 | 1 | 0 | 0 of 228 (XGBoost family) |
| XGBoost fixed | 9 | 6 | 5 | 1 | 0 | (same family) |
| MLP tuned (D2) | 9 | 6 | 1 | 0 | 0 | 42 of 108, all favouring the conventional MLP |
| MLP controlled (D2) | 9 | 6 | 4 | 1 | 1 | (same family) |
| LSTM tuned (D4) | 4 | 11 | 0 | 1 | 0 | 0 of 48 |
| LSTM controlled (D4) | 4 | 11 | 0 | 0 | 0 | (same family) |
| GARCH-X physics arms (F4: GX-H, GX-PE, GX-D, GX-ALL) | 4 | – | 3 (GX-H, GX-PE, GX-ALL) | 0 | 0 | 0 of 72 (F4 family) |
| GARCH-X conventional-feature control (F4: GX-RV) | 1 | – | 0 | 0 | 0 | (same family) |

GX-RV adds ln RV22_past, a conventional feature, so it is reported apart from the physics arms. Against B4, the QLIKE changes are: GX-H −3.4%, GX-PE −2.7%, GX-D +1.6%, GX-ALL −7.0%, GX-RV +1.4%.

**Reading.**
- Physics descriptors mostly lower QLIKE in linear and variance-equation models (Ridge 14/15; GARCH-X physics arms 3/4), less often in trees (8/9 tuned, 5/9 fixed), and rarely in neural networks (MLP 1/9 and 4/9; LSTM 0/4 and 0/4).
- They almost never lower MAE.
- No prespecified family establishes an incremental benefit.
- **F6 corrections apply here.** Weak correlation with RV22 does not establish incremental information. The diffusion exponent comes from the signed-return log-price path. GX-PE's distribution shift is a plausible partial explanation, not a causal one.

## 7. Preserved distinctions

- **Mapping.** Finance forecasts are sqrt(Σ E σ²), the QLIKE-consistent mapping; the secondary Monte Carlo mapping is a sensitivity column in `f7_leaderboard.csv`. ML forecasts are direct volatility forecasts, mostly trained on squared error. Part of Ridge's MAE lead is a mapping effect: B4's MAE falls from 0.008752 to 0.008587 with the secondary mapping, still above Ridge's 0.008342.
- **Feature timing.** F4 uses one more session of physics information than ML. GX-RV uses RV22_past row t−1.
- **Statistical families.** Families are unchanged and never pooled (synthesis §3). F5, F6 and F7 are outside any family.
- **Validation exceptions.** All are retained:
  - fold-1 B4 check 1 (`b4_reproduction_all_folds: false`);
  - the Mathematica warning on fold 2 GX-D;
  - the IG coordinate-resolution warning;
  - the discarded 16.68% M10 figure;
  - the five final targets that cannot be reconstructed inside the snapshot;
  - the membership references still missing (§2).
- **Holdout.** The holdout is excluded; the historical holdout aggregates are not used.
- **F5 one-day risk** is reported only in synthesis §5, never in this leaderboard.

## 8. Figures (aggregate only)

- `f7_1_panel_pooled_losses`: panel pooled RMSE, MAE and QLIKE. D4/controlled/L5's QLIKE is clipped and labelled.
- `f7_2_panel_fold_qlike`: per-fold QLIKE, log scale.
- `f7_3_panel_regime_qlike_rank`: QLIKE rank among all 91 models, by regime.

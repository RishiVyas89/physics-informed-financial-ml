# F7: consolidated scientific synthesis, finance stream (F0–F7) with the D0–D6 ML findings

Researcher 2. Final version, 12 Dec 2026, on `research/financial-econometrics`, **for joint review before PR #1 is merged into `main`**. It is based on [F7_results_report.md](F7_results_report.md), produced under [F7_plan.md](F7_plan.md) with Researcher 1's 21:41 IST amendments.

- **Nothing was trained, refitted, re-forecast or re-tested.**
- Archived test results appear only inside their original families. The holdout was not accessed.
- Each number is labelled as an archived aggregate or as a newly computed per-origin statistic. The new statistics were verified against the archives within documented tolerances (F7 report §1).

This replaces the pre-plan draft. The draft tables `synthesis_leaderboard_5day.csv` and `synthesis_regimes.csv` (from `build_synthesis_tables.py`) are superseded by `f7_leaderboard.csv` and `f7_regimes.csv`, and kept only as the draft record.

## 1. Common ground and what differs between the streams

| Item | Finance stream | ML stream (D0–D6) |
|---|---|---|
| Snapshot | `ml_dataset_v1_all_physics_dev.csv`, SHA-256 `7b85f7ac…c37c29`, 2,990 sessions to 2023-03-21 | same |
| Scoring population | the 1,008 development origins, TimeSeriesSplit(4, test 252, gap 5) | the same 1,008 origins: all **71** aligned configurations, verified per origin in F7 |
| Target | Y = sqrt(Σ_{j=1..5} r²_{t+j}), decimal, unannualised | same; targets bitwise equal in every archive |
| **Forecast mapping** | primary sqrt(Σ_h E[σ²_{t+h}\|F_t]) (QLIKE-consistent); secondary Monte Carlo E[sqrt Σ r²], a gap of about 6–10% (8% for B4) | direct volatility forecast, mostly trained on squared error (Ridge, XGBoost, MLP, LSTM). D5 uses a staged variance fit with a square-root map, plus a neural correction (P3/P4) |
| **Feature timing** | F2/F3/F5 use r_p for p ≤ t. **F4 uses one more session of physics information than ML** (physics row t+1 for σ²_{t+1}, computed from returns up to t). GX-RV uses RV22_past row t−1 | physics row t (lag 1); RV22_past row t (lag 0); sequence models use causal contexts ending at the origin |
| Estimation | training-only M window (from position 483) per fold; parameters frozen | outer-training rows per fold; tuned or controlled policies; five seeds per neural ensemble |
| QLIKE | z − log z − 1, z = Y² / max(Ŷ, 1e-6)² | same |

A cross-stream ranking mixes forecast skill with the estimand each model targets. Part of Ridge's MAE lead is a mapping effect: B4's MAE falls from 0.008752 to 0.008587 under the secondary mapping, still above Ridge E0's 0.008342.

## 2. Five-session volatility: joint 91-configuration leaderboard

There are 71 ML configurations (archived aggregates, reproduced per origin to 1.2e-14) and 20 finance configurations (ledgers, primary mapping, M window). The full table is `f7_leaderboard.csv`; the 22-member panel is in the F7 report §3.

| Loss | Lowest three of 91 | Notable positions |
|---|---|---|
| RMSE | B4 GARCH(1,1) 0.014131; GX-D 0.014136; GX-ALL-noD 0.014153 | Best ML: Ridge/E3 Absolute Physics, 0.014384 (rank 10) |
| MAE | Ridge/E0 0.008342; Ridge/E4 Centered Diffusion 0.008347; Ridge/E4 Raw Diffusion 0.008374 | Best finance: B4, 0.008752 (rank 19) |
| QLIKE | GX-ALL-noD 0.4456; GX-ALL 0.4461; GX-ALL-noH 0.4527 | Best ML: Ridge/E5 All Physics, 0.4914 (rank 12); B4 0.4795 (rank 9); D5/P2 0.5411 (rank 17) |

- **No configuration leads on more than one loss.** Variance-mapped GARCH forecasts lead RMSE and QLIKE, and squared-error Ridge leads MAE. This is D6-D's "loss- and model-specific usefulness", now on a 91-model population.
- **Physics descriptors give the lowest QLIKE in both streams.** GX-ALL is 6.96% below B4, and all-physics Ridge E5 is 41.5% below Ridge E0. In both cases MAE is worse. Both results are descriptive (§3).
- **Leadership depends on the fold.** A3 GJR-t leads all three losses in fold 1. The 2020 fold is led by GX-ALL-noD on QLIKE and by fixed XGBoost on RMSE and MAE. Pooled values are dominated by that fold.
- **Negative forecast.** D4/controlled/L5 has the only raw negative forecast and the only floor hit among the 91. Its official pooled QLIKE of 893,101.949 is retained.

## 3. Statistical evidence (original families, unchanged)

| Family | Tests | Holm rejections at 5% | Content |
|---|---|---|---|
| Finance C1–C5 (F2/F3) | 60 | 1 | C2 MAE at HAC lag 4 only: B4 has lower MAE than EWMA 0.94 (Holm p 0.010); bandwidth-sensitive |
| Finance F4 GARCH-X | 72 | 0 | smallest Holm p 0.133 |
| ML XGBoost | 228 | 0 | |
| ML D1 / D2 / D3 / D4 | 36 / 108 / 48 / 48 | 0 / 42 / 0 / 0 | all 42 D2 rejections favour the conventional MLP |
| ML D5 | 48 | 5 | P4 vs P3 QLIKE at all four bandwidths; P4 vs P2 MAE at lag 40 |
| F5 risk backtests | – | unadjusted diagnostics | outside any family (CL-17) |
| F6, F7 | – | descriptive only | |

Families are never pooled, and agreement across HAC lags is not replication. Failing to reject is not evidence of equivalence. The earlier Ridge physics comparisons are exploratory DM and bootstrap evidence without a Holm family.

## 4. Physics-guided and physics-augmented models

**D5, the key physics-guided structural model** (F7 report §5):
- **P4 vs its matched comparator P3.** Structural regularisation lowered QLIKE by 3.01% (d = −0.0200; Holm p from 2.9e-7 to 1.9e-3 across the four bandwidths). P4 is lower than P3 in every regime. RMSE worsened by 0.81%, and the MAE and SE contrasts are not rejected.
- **Wider comparators** (descriptive): generic regularisation P5 is lower than P4 on all three losses; the multiscale baseline P2 has the lowest D5 QLIKE; and B4 is lower than every D5 configuration on RMSE and QLIKE. No family compares D5 with GARCH.
- **Structure.** P2 is the ML analogue of a variance equation: an intercept plus non-negative daily, weekly and monthly terms. Its fitted variance shares are 46.72% weekly, 38.29% intercept, 9.86% daily and 5.13% monthly. These are shares of a fitted predictor, not separate physical processes.

**F4 GARCH-X**, as accepted by Researcher 1 (20:20 IST):
1. 0 of 72 tests reject. No incremental benefit is established against B4 or GX-RV.
2. The positive |r|-Hurst coefficient in all four folds (δ 0.22–0.38, SE ≈ 0.1) is an in-sample association, not evidence of causality or long memory. F1 §7 shows that short-memory GARCH reproduces DFA H of |r| between 0.73 and 0.93.
3. GX-ALL has the lowest QLIKE among the prespecified arms (0.4461, 6.96% below B4), with RMSE +0.3% and MAE +4.9%. It stays exploratory.
4. GX-H's gain is mainly in fold 2; GX-PE's largest gain is in fold 4.
5. The fold-1 B4 reproduction exception stands (`b4_reproduction_all_folds: false`), as does the Mathematica warning on fold 2 GX-D.
6. F4 is a prespecified exploratory development experiment.

**Across model classes** (F7 report §6). Only evaluated augmentations are counted; unevaluated matrix categories are coverage information only. Physics descriptors lowered pooled QLIKE in:
- Ridge: 14 of 15;
- XGBoost: 8 of 9 tuned, 5 of 9 fixed;
- MLP: 1 of 9 tuned, 4 of 9 controlled;
- LSTM: 0 of 4 tuned, 0 of 4 controlled;
- GARCH-X physics arms: 3 of 4 (GX-H, GX-PE and GX-ALL; not GX-D). None of the four lowered RMSE or MAE. The conventional-feature control GX-RV is reported separately: it lowered none of the three losses.

They almost never lowered MAE: only 1 of the 63 evaluated physics augmentations did (an MLP controlled configuration).

The same descriptors help linear and variance-equation models on a ratio loss and rarely help flexible networks. **F6 interpretive corrections apply:**
- Weak correlation with RV22 does not establish incremental predictive information.
- The diffusion exponent comes from the log-price path reconstructed from signed returns, not from |r|.
- The permutation-entropy shift is a plausible partial explanation of GX-PE's calm-period over-forecasting, not a demonstrated causal one.

## 5. One-day risk (F5), reported separately from the five-session leaderboard

The loss is −r_{t+1} over 1,007 origins. These are unadjusted adequacy diagnostics.

| | HS500 | EWMA-N | B4-N | A1 GARCH-t | F3 selected | expected |
|---|---|---|---|---|---|---|
| 95% exceedances | 53 | 60 | 71 | 75 | 82 | 50.4 |
| 99% exceedances | 16 (clustered) | 29 | 34 | 17 | 21 | 10.1 |

- **Coverage.** At 95%, Kupiec rejects B4, A1 and F3 selected.
- **Tail severity.** Gaussian ES is too small (McNeil–Frey p ≤ 0.002). Student-t ES severity is not rejected.
- **Joint scoring.** A1 has the best FZ0 at both levels; this is exploratory. A1 is not adequate at 99% (Kupiec p 0.046, Z2 p 0.021).
- **Volatility and risk forecasting differ.** Heavy tails did not significantly improve five-session volatility forecasts but matter for one-day tails. The QLIKE-based F3 selection rule does not pick good risk models.
- **By regime (F6).**
  - The GARCH family's 95% under-coverage is in the high regime (B4: 51 vs 32.7 expected).
  - HS500's correct overall 95% coverage hides errors that cancel (high: 45 vs 32.7; low plus medium: 8 vs 17.7).
  - A1's 99% excess comes mainly from calm regimes (low plus medium: 9 vs 3.5).

## 6. Regimes and stress (D4/D6-C labels; membership verified per origin)

**Membership** (F7 report §2):
- Rebuilding the labels from the snapshot gives the D4/D6-C assignment (129 / 224 / 655 / 140) and the D5 assignment (129 / 229 / 650 / 140). The two differ at 5 origins, all high → medium.
- The labels embedded in Researcher 1's archives agree with the matching rule at all 1,008 origins: D4 with the D4 rule; D2, D3 and D5 with the D5 rule.
- **Accepted as documented** (Researcher 1, 22:19 IST): the two historical regime rules, their 5 differing origins and the maximum 18% regime-QLIKE sensitivity.
- **Explicit limitation (not a merge blocker):** there are no independent historical membership references outside the archives. Ridge and XGBoost carry no embedded labels; their regime statistics are verified by exact recomputation against `robustness/regimes.csv`.

**Findings over 91 configurations** (QLIKE leaders unchanged under the D5 rule):
- **High regime and the retrospective extreme subset.** GX-ALL leads QLIKE in both (0.387; 1.046).
- **Calm conditions.** Calm regimes favour ML and asymmetric GARCH. Low QLIKE is led by D2/controlled/M10 (0.405); the best finance model there is A4 EGARCH-N (0.478). The retrospective "other" subset is led by XGB/fixed/X10 (0.271).
- **MAE.** ML configurations have the lowest MAE in every observable regime.
- **Stress concentration.** The worst 5% of origins carry 61–71% of squared error for the finance models, and 39–78% for ML.
- **Extreme subset.** Every finance model under-predicts there (ratio 0.45–0.83). ML ratios range from 0.38 to 1.06. The D2 physics MLPs with ratios near 1 also have the worst pooled RMSE and MAE: they forecast high everywhere, not specifically in stress.
- **Severe under-prediction.** For finance models, a median of 81% of severe misses fall in the retrospective extreme subset; for ML, 67%. Misses outside that subset are not necessarily in the calm regime.
- **Dynamics (F6).**
  - Persistence rises as 2020 enters the training window (B4: 0.932 → 0.953).
  - A −2σ shock raises variance 2.1–3.1 times as much as a +2σ shock.
  - Hurst of |r| and the signed-path diffusion exponent are highest in the extreme subset (z ≈ +1.1 to +1.25).

## 7. Computational records

- **Finance.**
  - Python and arch recursions agree to ≤ 1.4e-15.
  - Synthetic suites: F0 23/23, F3 60/60, F4 28/28, plus F2 and F5.
  - Mathematica 13.0.1 refits: F2 17/17; F4 16 fits within 7.2e-10.
  - F2–F4 had no failed fits and no floor hits.
- **F7 verification.**
  - Finance ledgers reproduce the JSON to 1.1e-16.
  - 71 ML configurations reproduce `master_scores.csv` to 1.2e-14 relative, and `robustness/regimes.csv` to 2.0e-14.
  - Error concentration reproduces to 5.6e-17.
  - Regime-table coverage is 71 × 4.
- **ML.** D6-A/B/C integrity is unchanged ([d6d_scientific_synthesis.md](../d6d_scientific_synthesis.md)).
- Environments, seeds, order and checksums: [F7_reproducibility_report.md](F7_reproducibility_report.md) and [F7_integration_inventory.md](F7_integration_inventory.md).

## 8. Limitations (all retained)

- **Design.** A single index, one five-session horizon and one evolving chronology. Folds are confounded with regimes, and fold 2 (2020) dominates pooled losses. Fold 1's training window contains no crash.
- **Development-period status.** All results come from repeatedly reviewed development data and remain exploratory. The original holdout was used only for historical ML benchmarks; the finance stream never accessed it.
- **Targets.** The last five targets cannot be reconstructed inside the snapshot.
- **Cross-stream confounds.** Mapping, objective and feature-timing differences confound comparisons; F4's extra session of physics information favours F4. Common scoring origins do not imply identical training populations.
- **Rankings.** Ranks over 91 configurations carry selection bias. Tuned and controlled policies answer different questions.
- **F4 feature freezing.** F4 freezes features over the horizon (factor median 1–7%, maximum 64%).
- **F3 selection** is unstable, with a different winner in each fold.
- **F5.** Low power at 99%; the McNeil–Frey and Z2 simulation assumptions (CL-15, CL-16) apply.
- **Regime cells.** The low cell has 129 origins, from folds 1 and 3 only. The extreme subset is retrospective and clustered. ML phases used two threshold rules (5 origins differ).
- **Validation exceptions.**
  - fold-1 B4 check 1;
  - the Mathematica warning on fold 2 GX-D;
  - the IG coordinate-resolution warning;
  - the discarded 16.68% M10 figure;
  - the membership references still missing.
- **Interpretation.** No long memory, latent roughness, causal effect or physical law is identified.

## 9. Conclusion

On 1,008 aligned origins and 91 configurations:
- Gaussian GARCH(1,1) has the lowest pooled RMSE.
- Squared-error Ridge has the lowest MAE, partly because of the mapping.
- **GX-ALL-noD (QLIKE 0.4456) leads the descriptive finance leaderboard and the full 91-model QLIKE ranking.** It is the leave-one-out arm that drops the diffusion feature. **GX-ALL (0.4461) is the best principal physics-augmented arm.**
- The best ML QLIKE is all-physics Ridge E5 (0.4914). Physics-augmented variance and linear models therefore reach the lowest QLIKE in both streams.
- These rankings are descriptive. GX-ALL-noD was not a prespecified principal arm, and no F4 test rejects.

Within the prespecified test families, few contrasts survive Holm:
- one finance contrast (B4 vs EWMA on MAE, bandwidth-sensitive);
- 42 D2 tests, all favouring the conventional MLP over physics-augmented MLPs;
- five D5 tests. Four are the structural-regularisation contrast against its matched P3, a QLIKE benefit with an RMSE cost; one is P4 vs P2 on MAE.

No family establishes an incremental benefit from adding physics descriptors as features.

Stress periods dominate every model's errors, and no model is best in every regime. For one-day tail risk, Student-t innovations matter, and no model is adequate at 99%.

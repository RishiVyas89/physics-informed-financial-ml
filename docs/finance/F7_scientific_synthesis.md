> **DRAFT: pending F7 plan approval.** Written before Researcher 1's 20:22 IST review of F6 (12 Dec 2026). It will be revised after F7 runs (see [F7_plan.md](F7_plan.md)).

# F7: consolidated scientific synthesis, finance stream (F0–F6) with the D0–D6 ML findings

Researcher 2, prepared 12 Dec 2026 on `research/financial-econometrics` for **joint review before any merge into `main`**. Nothing here was refitted, re-forecast or re-tested. Every number is read from archived aggregate outputs: the finance `f2`–`f6` JSON files, and for the ML stream `results/tables/consolidated/master_scores.csv` and `results/tables/robustness/regimes.csv`. No new hypothesis family is introduced. The holdout was not accessed. The original statistical families keep their own multiplicity corrections. Tables: [synthesis_leaderboard_5day.csv](../../results/tables/finance/synthesis_leaderboard_5day.csv) and [synthesis_regimes.csv](../../results/tables/finance/synthesis_regimes.csv), built by [build_synthesis_tables.py](../../python/finance/build_synthesis_tables.py).

## 1. Common ground and what differs between the streams

| Item | Finance stream | ML stream (D0–D6) |
|---|---|---|
| Snapshot | `ml_dataset_v1_all_physics_dev.csv`, SHA-256 `7b85f7ac…c37c29`, 2,990 sessions to 2023-03-21 | same |
| Scoring population | 1,008 development origins, folds TimeSeriesSplit(4, test 252, gap 5); identical origins, folds and targets (atol 1e-12) | 71 configurations verified on the same 1,008 origins |
| Target | Y = sqrt(Σ_{j=1..5} r²_{t+j}), decimal, unannualised | same |
| **Forecast mapping** | primary sqrt(Σ_h E[σ²_{t+h}\|F_t]), the QLIKE-consistent variance forecast. Secondary: Monte Carlo E[sqrt(Σ r²)] (10,000 paths); this gap is about 6–10% (8% for B4) | direct volatility forecast, mostly trained by squared error (Ridge, XGBoost, MLP, LSTM); D5 by staged variance fit |
| **Feature timing** | F2/F3/F5 use returns r_p for p ≤ t only. **F4 GARCH-X uses one more session of physics information than ML**: σ²_{t+1} uses the physics row t+1, computed from returns up to t (all 16 features are stored with lag 1, verified to 4.3e-15). GX-RV uses ln RV22_past at row t−1 | physics row t (lag 1: returns up to t−1); RV22_past at row t (lag 0) |
| Estimation | training-only M window (P0 = 483) per fold, parameters frozen, filtered through scoring | outer-training rows per fold; tuned or controlled policies |
| QLIKE | z − log z − 1, z = Y²/max(Ŷ, 1e-6)² | same |

Because of the mapping and objective differences, a cross-stream ranking mixes forecast skill with the estimand each model targets. That is why GARCH models lead on QLIKE and Ridge leads on MAE (F2 §4: the secondary mapping lowers B4 MAE from 0.008752 to 0.008587, still above Ridge E0's 0.008342).

## 2. Five-day volatility leaderboard (1,008 origins; finance primary mapping, M window)

These are descriptive pooled values from 91 rows: 20 finance and 71 ML. Ranks are out of 91.

| Model | Stream | RMSE | MAE | QLIKE | RMSE / MAE / QLIKE rank |
|---|---|---|---|---|---|
| GX-ALL-noD (F4 LOO arm) | finance | 0.014153 | 0.009078 | **0.4456** | – / – / 1 |
| GX-ALL (F4, exploratory) | finance | 0.014178 | 0.009179 | 0.4461 | 4 / 50 / 2 |
| A1 GARCH-t (F3) | finance | 0.014397 | 0.009235 | 0.4671 | 11 / 51 / 6 |
| **B4 GARCH(1,1)-N** | finance | **0.014131** | 0.008752 | 0.4795 | **1** / 19 / 9 |
| F3 selected | finance | 0.015928 | 0.009028 | 0.5833 | – |
| Ridge E5 All Physics | ML | 0.015666 | 0.009461 | 0.4914 | best ML QLIKE |
| Ridge E3 Absolute Physics | ML | 0.014384 | 0.008490 | 0.5672 | best ML RMSE |
| **Ridge E0 Conventional** | ML | 0.014593 | **0.008342** | 0.8399 | 18 / **1** / 78 |
| D1 MLP ensemble | ML | 0.016340 | 0.009127 | 0.6536 | 39 / 45 / 40 |
| D5 P4 structural hybrid | ML | 0.016610 | 0.009065 | 0.6448 | – |

The full table is in the CSV. Reading:
- **Loss-specific leaders.** GARCH-family variance forecasts hold the lowest RMSE and the lowest QLIKE values. Squared-error ML models, mainly Ridge, hold the lowest MAE values (the top 10 MAE are all ML). No model leads on all three losses, in either stream. This agrees with D6-D's "loss- and model-specific usefulness".
- **Physics descriptors give the largest QLIKE reductions in both streams.** All-physics Ridge E5 is 41.5% below Ridge E0. GX-ALL is 6.96% below B4 (0.4461 vs 0.4795). Both worsen MAE. In both streams the gain is descriptive only (§4).
- The leaderboard is descriptive. Pooled values are dominated by fold 2 (2020).

## 3. Statistical evidence (original families, unchanged)

| Family | Tests | Holm rejections at 5% | Content |
|---|---|---|---|
| Finance primary C1–C5 (F2/F3) | 60 | 1 | C2 MAE at HAC lag 4 only: B4 has lower MAE than EWMA 0.94 (Holm p 0.010). Bandwidth-sensitive, not robust. No difference established for B4 vs Ridge E0, F3-selected vs B4, Ridge E0 or MLP D1 |
| Finance F4 GARCH-X | 72 | 0 | smallest Holm p 0.133 (GX-H vs B4 MAE, lag 4, favouring B4) |
| ML XGBoost | 228 | 0 | |
| ML D1 / D2 / D3 / D4 | 36 / 108 / 48 / 48 | 0 / 42 / 0 / 0 | all 42 D2 rejections favour the conventional MLP |
| ML D5 | 48 | 5 | P4 vs P3 QLIKE (4 bandwidths); P4 vs P2 MAE (lag 40) |
| F5 risk backtests | n/a | unadjusted diagnostics | not a test family (CL-17) |
| F6 | none | descriptive only | |

The four HAC lags are bandwidth checks of one hypothesis. No family is pooled with another. Failing to reject is not evidence of equivalence.

## 4. F4 GARCH-X, as accepted by Researcher 1 (20:20 IST, 12 Dec 2026)

1. None of the 72 tests rejects after Holm. No incremental forecasting benefit is established against B4 or GX-RV.
2. The positive |r|-Hurst coefficient in all four folds (δ 0.25 / 0.22 / 0.38 / 0.34, SE ≈ 0.1) is an in-sample association. It does not establish causality, genuine long-range memory or incremental forecasting value. F1 §7 shows that short-memory GARCH reproduces DFA H of |r| between 0.73 and 0.93.
3. GX-ALL has the lowest descriptive pooled QLIKE among the prespecified F4 arms (0.4461, 6.96% below B4; the LOO arm GX-ALL-noD is 0.4456). It worsens RMSE (+0.3%) and MAE (+4.9%). Its status stays exploratory.
4. GX-H's QLIKE gain comes mainly from fold 2; GX-PE's largest gain is in fold 4.
5. B4 fails reproduction check 1 in fold 1 (1.02e-4 against the frozen 1e-4 limit). This is accepted without loosening the tolerance; `b4_reproduction_all_folds: false` stands. Mathematica 13.0 refits agree for all 16 fits, with a FindMinimum warning on fold 2 GX-D.
6. F4 is a prespecified exploratory development experiment, not independent confirmatory evidence.

## 5. One-day risk (F5), reported separately from the five-day leaderboard

Loss is −r_{t+1} on 1,007 origins. These are unadjusted model-adequacy diagnostics.
- **95% VaR exceedances** (50.4 expected): HS 53, EWMA 60, B4 71, A1 75, F3 selected 82. Kupiec rejects for B4, A1 and F3 selected.
- **99% VaR exceedances** (10.1 expected): HS 16 (clustered), EWMA 29, B4 34, A1 17, F3 selected 21. A1 is not adequate at 99% (Kupiec p 0.046, Z2 p 0.021).
- **ES.** Gaussian ES is too small (McNeil–Frey p ≤ 0.002). Student-t ES severity is not rejected.
- **Joint scoring.** A1 GARCH-t has the best FZ0 at both levels. This ranking is exploratory.
- **Volatility models and risk models differ.** Heavy tails did not improve five-day volatility forecasts significantly, but they matter for one-day tails. The F3 selection rule, built for volatility QLIKE, does not pick good risk models.
- **F6 regime decomposition.** GARCH 95% under-coverage sits in the high regime (B4 51 vs 32.7 expected). HS's correct overall 95% coverage hides errors that cancel (high 45 vs 32.7 expected; low plus medium 8 vs 17.7). A1's 99% excess comes mainly from calm regimes (low plus medium 9 vs 3.5).

## 6. Regimes and stress (F6 and D6-C; same definitions, same 129 / 224 / 655 / 140 origins)

Observable regimes (terciles of RV22_past at the origin, thresholds from outer training) are kept apart from the retrospective extreme subset (target ≥ 95th percentile of the training target). F6 reproduces the D6-C thresholds to 7.6e-17 and the Ridge and MLP regime statistics to 1.5e-14. This is aggregate-based verification, not an independent per-origin membership check (see F7_plan.md).

| Regime (n) | Best finance QLIKE | B4 QLIKE | Best ML QLIKE | Best finance MAE | Best ML MAE |
|---|---|---|---|---|---|
| low (129) | A4 EGARCH-N 0.478 | 0.540 | D2/controlled/M10 0.405 | A5 0.00527 | D4/controlled/L2 0.00478 |
| medium (224) | GX-H 0.529 | 0.631 | D2/controlled/M3 0.625 | GX-RV 0.00666 | XGB/tuned/X6 0.00605 |
| high (655) | GX-ALL 0.387 | 0.416 | Ridge E5 Abs+Raw 0.421 | B4 0.01002 | Ridge E4 All Diffusion 0.00964 |
| extreme, retrospective (140) | GX-ALL 1.046 | 1.490 | D2/controlled/M9 1.059 | A3 GJR-t 0.02167 | Ridge E5 All Physics 0.02193 |

The "best" entries are minima over many configurations and carry selection bias; they are descriptive only. Findings:
- **Errors concentrate in stress.** The worst 5% of origins carry 61–71% of squared loss for the finance models, and 77.7% for D4 L1.
- **Every model under-predicts in the extreme subset** (forecast/target ratio 0.45–0.83).
- **Severe under-prediction.** 72–90% of GARCH-family severe misses fall in the extreme subset. ML has 58% there and 32 outside it (B4 has 7); "outside the extreme subset" is not the observable calm regime and includes high-regime origins. GX-ALL has the fewest severe misses (31; B4 49).
- **No model is best in every regime.** Asymmetric GARCH models win in calm periods and lose in turbulence; heavy-tailed and physics GARCH-X models do the reverse; ML references have the lowest MAE in the observable regimes.
- **Dynamics.** Persistence rises as 2020 enters the training window (B4 0.932 → 0.953). A −2σ shock raises variance 2.1–3.1 times as much as a +2σ shock.
- **Physics features in turbulence.** Hurst of |r| and the diffusion exponent (computed from the log-price path reconstructed from signed returns, not from |r|) are highest in the extreme subset (z ≈ +1.1 to +1.25). Their weak correlation with RV22 does not establish incremental predictive information. pe_abs_r_252_m3 sits about −2 training SD throughout scoring; this distribution shift is a plausible partial, not demonstrated causal, explanation of GX-PE's calm-period over-forecasting. GX-H's intercept multiplier is 1.41 in the extreme subset vs 1.24 elsewhere.

## 7. Computational records

- Finance:
  - Python and arch agree to ≤ 1.4e-15 on recursions and ≤ 4.5e-13 on likelihoods (F3, 60 fits).
  - Synthetic suites: F0 23/23, F2, F3 60/60, F4 28/28, F5.
  - Mathematica 13.0.1 independent refits: F2 17/17 agree; F4 16 fits, log-likelihood within 7.2e-10.
  - No fit failed or needed a retry in F2–F4. No QLIKE floor hits.
- ML: integrity of D6-A/B/C as recorded in [d6d_scientific_synthesis.md](../d6d_scientific_synthesis.md), "Evidence integrity". These records are unchanged by this work.
- Environments, seeds, execution order and checksums: [F7_reproducibility_report.md](F7_reproducibility_report.md) and [F7_integration_inventory.md](F7_integration_inventory.md).

## 8. Limitations (all retained)

- This is a single index, a single five-session horizon and one evolving chronology. Folds are confounded with regimes, and fold 2 (2020) dominates pooled losses. Fold 1's training window contains no crash.
- All results are development-period and repeatedly reviewed. They remain exploratory even where forecasts were generated chronologically. The original holdout was used only for historical ML benchmarks, and the finance stream never accessed it.
- The last five targets cannot be reconstructed inside the snapshot (inherited).
- Mapping, objective and feature-timing differences (§1) confound cross-stream comparisons. F4's extra session of physics information favours F4 relative to ML.
- The F4 forecasts freeze features over the five-step horizon. The factor |e^{δΔz} − 1| has medians of 1–7% and a maximum of 64%.
- The F3 selection is unstable (a different winner in each fold).
- F5 has low power at 99%. McNeil–Frey and Z2 rely on simulation assumptions (CL-15, CL-16).
- F6 regime cells are small: low has 129 origins, from folds 1 and 3 only. The extreme subset is retrospective and clustered.
- Physics descriptors are statistical representations. No long memory, latent roughness, causal effect or physical law is identified.

## 9. Conclusion

Across 1,008 aligned origins, Gaussian GARCH(1,1) is a strong five-day benchmark: it has the lowest pooled RMSE of 91 forecasts and a QLIKE far below Ridge E0. Ridge leads on MAE, partly because of the forecast mapping. Physics-augmented forecasts reach the lowest QLIKE in both streams (GX-ALL; Ridge E5), but no prespecified family establishes an incremental benefit after Holm. The only finance rejection is a bandwidth-sensitive MAE advantage of B4 over EWMA. For one-day tail risk, Student-t innovations matter, and no model is adequate at 99%. Stress periods dominate the errors for every model.

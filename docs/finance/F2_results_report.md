# F2: conventional volatility models on the development folds

Researcher 2, finance stream. Run 2026-12-12 on `research/financial-econometrics` under **protocol v1.0** ([f_protocol_v1.0.json](../../python/finance/f_protocol_v1.0.json); [decision log](protocol_v1.0_decision_log.md)).

**Scope.** This run fits and scores the five F2 models on the 1,008 development scoring origins (4 folds × 252). There are no F3 models yet. **No p-value here is Holm-adjusted.** The primary 60-test family is completed in F3, and Holm is applied once then (decision 1). The D0–D6 ML results were only read, as references.

## 1. Run integrity

- **Inputs.** The snapshot's SHA-256 was verified before parsing, the snapshot ends at the 2023-03-21 cutoff, and every return from position 1 onwards is finite.
- **Folds.** They come from the audited `evaluate_xgboost_physics.folds`. The independent `fold_plan` agrees exactly (CL-5).
- **Alignment.** The 1,008 origins, their folds and their targets equal the tracked Ridge E0 reference (atol 10⁻¹²). **Ridge E0 reproduces its archived scores exactly: RMSE 0.014593, MAE 0.008342, QLIKE 0.839942.**
- **Information sets.**
  - Each fold is estimated on its training-only M window: positions 483 to 1976, 2228, 2485 or 2737.
  - Parameters are then frozen and filtered through every session up to each origin, including the purge sessions 2429–2433.
  - The forecast at origin t uses r_p for p ≤ t only.
- **Failures and flags (R1–R5).** No model failed in any fold or window, no fit needed a retry, and no EWMA λ hit a bound.
- **Independent check** ([F2_real_refit.wl](../../mathematica/finance/F2_real_refit.wl), Mathematica 13.0.1; [compare_f2_real.py](../../python/finance/compare_f2_real.py)): **17/17 agree.**
  - Forecasts from the parameter-free models, and B4 forecasts and log-likelihood at Python's parameters: within 10⁻¹² (worst 9×10⁻¹⁵).
  - Independent B4 estimates on M and L: parameters within 1.1×10⁻⁴ relative, log-likelihood within 4×10⁻⁷, forecasts within 3.1×10⁻⁵.
  - B3 and B2b: closer still.
- **Runtime.** About 13 s for the Python run (including 10,000-path Monte Carlo for the secondary mapping at every origin) and 30 s for Mathematica.

## 2. Pooled scores, M window, primary mapping (1,008 origins)

| Model | RMSE | MAE | QLIKE | mean forecast |
|---|---|---|---|---|
| Ridge E0 (ML reference, D-stream) | 0.014593 | **0.008342** | 0.8399 | 0.02196 |
| B1 HV22 | 0.017388 | 0.010511 | 0.6069 | 0.02664 |
| B2 EWMA 0.94 | 0.016723 | 0.010545 | 0.5319 | 0.02742 |
| B2b EWMA-ML (secondary model) | 0.016543 | 0.010307 | 0.5425 | 0.02712 |
| B3 ARCH(1) | 0.018364 | 0.010700 | 0.8588 | 0.02268 |
| B4 GARCH(1,1) | **0.014131** | 0.008752 | **0.4795** | 0.02501 |

The mean target is 0.02524.

**QLIKE by fold:**

| Model | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| Ridge E0 | 0.770 | 1.757 | 0.444 | 0.389 |
| B1 HV22 | 1.023 | 0.603 | 0.543 | 0.259 |
| B2 EWMA 0.94 | 0.897 | 0.557 | 0.437 | 0.236 |
| B2b EWMA-ML | 0.902 | 0.564 | 0.466 | 0.238 |
| B3 ARCH(1) | 1.409 | 1.047 | 0.497 | 0.482 |
| B4 GARCH(1,1) | 0.689 | 0.526 | 0.397 | 0.307 |

**RMSE by fold:**

| Model | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| Ridge E0 | 0.02121 | 0.01453 | 0.00707 | 0.01186 |
| B1 HV22 | 0.02310 | 0.02173 | 0.00810 | 0.01175 |
| B2 EWMA 0.94 | 0.02251 | 0.02061 | 0.00754 | 0.01140 |
| B2b EWMA-ML | 0.02260 | 0.01988 | 0.00755 | 0.01146 |
| B3 ARCH(1) | 0.02625 | 0.01965 | 0.00994 | 0.01324 |
| B4 GARCH(1,1) | 0.01975 | 0.01434 | 0.00762 | 0.01204 |

**Reading.**
- **QLIKE.** GARCH(1,1) has the lowest pooled QLIKE, and Ridge E0 is worse than every model except ARCH(1). Ridge's QLIKE is driven by fold 2 (1.757), where it under-forecasts volatility; QLIKE penalises under-prediction heavily. Ridge's mean forecast (0.0220) is about 13% below the mean target (0.0252), while B4's mean primary forecast is close to it.
- **RMSE.** Pooled, B4 and Ridge are close: B4 is better in folds 1–2 and worse in folds 3–4.
- **MAE.** Ridge is best on MAE in every comparison.
- **ARCH(1)** is clearly inadequate: its persistence is too short (see §5).
- **EWMA** has no mean reversion and over-forecasts on average (mean 0.0274). That costs it on RMSE and MAE, but it is competitive on QLIKE in the calmer folds 3–4.

## 3. Protocol comparisons C1 and C2 (primary family members; unadjusted)

The test is the reused session-aware HAC Diebold–Mariano test, with d = loss(B4) − loss(reference); negative values favour B4. The four lags are **bandwidth sensitivity checks of one hypothesis per row, not independent tests** (decision 1).

| Comparison | Loss | mean loss difference | DM, lags 4 / 10 / 20 / 40 | p (unadjusted), lags 4 / 10 / 20 / 40 |
|---|---|---|---|---|
| C1: B4 vs Ridge E0 | squared error | −1.33×10⁻⁵ | −0.80 / −0.72 / −0.74 / −0.80 | 0.422 / 0.472 / 0.457 / 0.423 |
| C1: B4 vs Ridge E0 | absolute error | +4.1×10⁻⁴ | 1.64 / 1.65 / 1.84 / 2.05 | 0.101 / 0.099 / 0.066 / 0.040 |
| C1: B4 vs Ridge E0 | QLIKE | −0.360 | −1.98 / −1.80 / −1.76 / −1.77 | 0.047 / 0.072 / 0.078 / 0.077 |
| C2: B4 vs EWMA 0.94 | squared error | −8.0×10⁻⁵ | −2.90 / −2.24 / −1.83 / −1.47 | 0.004 / 0.025 / 0.067 / 0.141 |
| C2: B4 vs EWMA 0.94 | absolute error | −1.79×10⁻³ | −3.76 / −2.78 / −2.23 / −1.85 | <0.001 / 0.005 / 0.026 / 0.064 |
| C2: B4 vs EWMA 0.94 | QLIKE | −0.052 | −1.73 / −1.47 / −1.40 / −1.34 | 0.084 / 0.141 / 0.161 / 0.180 |

**Paired within-fold moving-block bootstrap, 95% intervals.** These use 5,000 replicates and seed 42, and never cross a gap or a fold. The RMSE row is the RMSE difference, not the MSE difference.

| Comparison | Loss | difference | block 5 | block 20 | block 60 |
|---|---|---|---|---|---|
| C1 | RMSE | −0.00046 | [−0.00106, 0.00080] | [−0.00077, 0.00087] | [−0.00056, 0.00060] |
| C1 | MAE | +0.00041 | [−0.00003, 0.00094] | [0.00008, 0.00089] | [0.00020, 0.00081] |
| C1 | QLIKE | −0.360 | [−0.756, −0.066] | [−0.782, −0.044] | [−0.669, −0.192] |
| C2 | RMSE | −0.00259 | [−0.00396, −0.00115] | [−0.00523, −0.00019] | [−0.00426, 0.00008] |
| C2 | MAE | −0.00179 | [−0.00266, −0.00098] | [−0.00324, −0.00054] | [−0.00287, −0.00036] |
| C2 | QLIKE | −0.052 | [−0.108, 0.009] | [−0.094, 0.029] | [−0.062, 0.018] |

**Reading, before any multiplicity correction:**
- **C1.** GARCH(1,1) beats Ridge E0 on QLIKE: the bootstrap intervals exclude zero at every block length, and the DM p-values are 0.05–0.08. It is worse on MAE: the intervals exclude zero at blocks 20 and 60, and the DM p-values are 0.04–0.10. There is no detectable RMSE difference.
- **C2.** GARCH(1,1) beats EWMA 0.94 on MAE fairly consistently across bandwidths, and on RMSE at short bandwidths only. The QLIKE difference is not distinguishable from zero.
- **Holm.** With all 60 tests under Holm, the threshold for the smallest p-value is 0.05/60 ≈ 0.0008. Only the C2 absolute-error test at lag 4 (p = 0.0002) is below it. Whether anything survives depends on the complete family, so **no confirmatory claim is made in F2.**

## 4. Mapping (decision 3) and window (decision 2) sensitivity, descriptive only

**Primary vs secondary mapping (M window):**

| Model | primary RMSE / MAE / QLIKE | secondary RMSE / MAE / QLIKE | mean primary | mean secondary |
|---|---|---|---|---|
| B2 EWMA 0.94 | 0.016723 / 0.010545 / 0.5319 | 0.016349 / 0.010061 / 0.5635 | 0.02742 | 0.02585 |
| B2b EWMA-ML | 0.016543 / 0.010307 / 0.5425 | 0.016173 / 0.009828 / 0.5805 | 0.02712 | 0.02551 |
| B3 ARCH(1) | 0.018364 / 0.010700 / 0.8588 | 0.019166 / 0.010834 / 1.0571 | 0.02268 | 0.02031 |
| B4 GARCH(1,1) | 0.014131 / 0.008752 / 0.4795 | 0.014300 / 0.008587 / 0.5422 | 0.02501 | 0.02301 |

The real-data Jensen gap is about 6–10% (8% for B4). As decision 3 predicts:
- **QLIKE** is better with the primary mapping for every model, because the primary mapping is the QLIKE-consistent forecast.
- **MAE** is better with the secondary mapping for every model.
- **RMSE** is better with the secondary mapping for the over-forecasting EWMA models, and worse for B3 and B4, whose primary forecasts are already at or below the mean target.

So part, but not all, of Ridge's MAE advantage over B4 is a mapping effect. With the secondary mapping, B4's MAE drops from 0.008752 to 0.008587, still above Ridge's 0.008342.

**M vs L estimation window (primary mapping):**

| Model | M: RMSE / MAE / QLIKE | L: RMSE / MAE / QLIKE |
|---|---|---|
| B1 HV22 | 0.017388 / 0.010511 / 0.6069 | identical (no parameters) |
| B2 EWMA 0.94 | 0.016723 / 0.010545 / 0.5319 | identical to 6 d.p. (the start value has decayed) |
| B2b EWMA-ML | 0.016543 / 0.010307 / 0.5425 | 0.016353 / 0.010232 / 0.5370 |
| B3 ARCH(1) | 0.018364 / 0.010700 / 0.8588 | 0.018602 / 0.011045 / 0.8346 |
| B4 GARCH(1,1) | 0.014131 / 0.008752 / 0.4795 | 0.014115 / 0.008899 / 0.4659 |

The longer history raises B4's persistence slightly (0.952–0.962 on L, against 0.932–0.954 on M). It lowers QLIKE a little and raises MAE a little. The differences are small next to the model differences, so the matched-history convention M does not drive the conclusions.

## 5. Training-only estimates and diagnostics (M window; percent scale; robust s.e.)

| Fold | M window | ω | α | β | α+β | half-life (sessions) | Ljung–Box z², p (10) | ARCH-LM z, p | B3 α | B2b λ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 483–1976 | 0.0455 (0.0133) | 0.172 (0.033) | 0.760 (0.039) | 0.932 | 9.8 | 0.138 | 0.529 | 0.313 | 0.9413 |
| 2 | 483–2228 | 0.0481 (0.0122) | 0.204 (0.032) | 0.736 (0.034) | 0.941 | 11.4 | 0.105 | 0.705 | 0.419 | 0.9244 |
| 3 | 483–2485 | 0.0453 (0.0112) | 0.204 (0.031) | 0.750 (0.031) | 0.954 | 14.9 | 0.378 | 0.583 | 0.542 | 0.9196 |
| 4 | 483–2737 | 0.0461 (0.0107) | 0.197 (0.028) | 0.756 (0.029) | 0.953 | 14.3 | 0.315 | 0.494 | 0.523 | 0.9232 |

- **GARCH(1,1)** parameters are stable across folds. α is high (about 0.2) and β is moderate (about 0.75), and persistence rises once 2020 enters the window. The standardised residuals show no remaining ARCH effects in any fold.
- **ARCH(1)** leaves strong ARCH effects in every fold (p < 10⁻⁴), and its half-life is about 1 session, so its 5-step forecasts collapse towards the unconditional variance.
- **EWMA** (λ ≈ 0.92–0.94) also leaves significant ARCH effects (p 0.001–0.01).

The full diagnostics, including Ljung–Box on z at lags 5/10/22, log-likelihoods, AIC/BIC and the L-window fits, are in `results/tables/finance/f2_results.json`.

## 6. Limitations

- These are development-period results. They will feed the F3 comparisons and are exploratory until the 60-test family is completed and Holm-adjusted.
- Each fold's scoring block is only 252 sessions, with strongly autocorrelated losses because consecutive 5-day targets overlap. The DM and bootstrap intervals account for this, but power is limited, and fold 2 (2020) dominates every pooled loss.
- Ridge E0 is trained by squared error. The comparison mixes forecast skill with the target each model estimates (§4, decision 3).

## 7. Files

Committed (aggregate only, no dates and no per-origin values):
- `results/tables/finance/f2_results.json`
- `results/tables/finance/f2_mathematica_real.json` (parameters and log-likelihoods)
- `results/tables/finance/f2_real_crosscheck.json`

Private (gitignored; dated or per-origin):
- `results/tables/finance/private/f2_forecasts.csv`
- `results/tables/finance/private/f2_mathematica_forecasts.json`
- `results/tables/finance/private/f2_real_windows.json`

Reproduce:

```powershell
.\.venv-finance\Scripts\python.exe python/finance/run_f2.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F2_real_refit.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f2_real.py
```

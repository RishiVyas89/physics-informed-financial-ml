# F3: advanced volatility models, selection, and the primary test family

Researcher 2, finance stream. Run 2026-12-12 on `research/financial-econometrics` under **protocol v1.0** ([f_protocol_v1.0.json](../../python/finance/f_protocol_v1.0.json)).

**Scope.** This run covers:
- the five candidates A1–A5;
- per-fold selection by inner-validation QLIKE;
- training-only diagnostics;
- the **complete 60-test primary family (C1–C5), with Holm applied once**.

The MLP D1 forecasts (C5) were read from the private Researcher 1 outputs and were not modified. Nothing in D0–D6 was changed.

## 1. Run integrity

- **Same integrity path as F2.**
  - The snapshot's SHA-256 is verified before parsing.
  - Folds come from the audited code, and the independent plan agrees exactly.
  - The 1,008 origins, folds and targets equal the Ridge E0 reference.
- **The other references** match the same origins and targets:
  - The MLP D1 ensemble equals the mean of its five seeds.
  - The F2 forecasts (B4, EWMA) are read back from the private F2 output.
  - **C1 and C2 reproduce the F2 p-values exactly.**
- **Independent check, as specified in the protocol (`estimation.independent_checks`).** In all 60 fits (5 models × 4 folds × inner/M/L):
  - the project's own variance recursion equals arch's conditional variance (max rel. gap 1.4×10⁻¹⁵);
  - the project's own log-likelihood equals arch's (max gap 4.5×10⁻¹³).
- **EGARCH multi-step (decision 6).** The project's seeded simulator is primary. arch's simulation, fed the same seeded draws, agrees to 4×10⁻¹⁶ at the first three origins of every fold. The simulated expected 5-day variance agrees with the exact value (closed form for Gaussian, quadrature for GED): max |z| = 3.4 over 252 origins per fold, mean z between −0.12 and 0.06, and a gap in the primary RV5 forecast of at most 0.65% (§7).
- **Flags (R1–R5).** No candidate failed in any inner, M or L window, no fit needed a retry, and **no fitted ν is at a bound.** GED ν ranges from 1.27 to 1.33, well above 1.05; t ν ranges from 5.1 to 6.1.
- **Synthetic validation** ([test_f3_synthetic.py](../../python/finance/test_f3_synthetic.py)): 60/60, run before any real-data fit. It covers:
  - recursions and likelihoods against arch;
  - the optimum beating the true parameters, and recovery over 6 replications;
  - out-of-sample analytic forecasts against arch;
  - EGARCH simulation against arch with a seeded `rng`, and against exact moments;
  - the GED ν bound (enforced at 1.05 and flagged);
  - no look-ahead, and state updates at every session;
  - selection and tie-breaking, plus R2 failure handling;
  - the retry and failure rules.
- **Implementation conventions.** CL-7 to CL-10 were recorded in [protocol_clarifications.md](protocol_clarifications.md) before the real-data fit. Researcher 1 acknowledged them as implementation clarifications on 12 Dec 2026 at 18:03 IST, after reviewing these results (§10):
  - CL-7: retry vectors for γ and ν;
  - CL-8: the seed for inner-validation forecasts;
  - CL-9: the EGARCH start value;
  - CL-10: the bound tolerance and exact ties.
- **Mathematica** was not run for F3. The protocol requires the Mathematica refit for B4 only (done in F2); the F3 independent check is the own-likelihood check above.
- **Runtime:** 44 s.

## 2. Selection (decision 4): inner-validation QLIKE, primary mapping

| Fold | A1 GARCH-t | A2 GJR-N | A3 GJR-t | A4 EGARCH-N | A5 EGARCH-GED | **selected** |
|---|---|---|---|---|---|---|
| 1 | 0.511 | 0.429 | 0.416 | 0.421 | **0.410** | A5 EGARCH-GED |
| 2 | 0.626 | 0.571 | **0.570** | 0.578 | 0.573 | A3 GJR-t |
| 3 | **0.560** | 0.963 | 1.000 | 1.471 | 1.506 | A1 GARCH-t |
| 4 | 0.416 | 0.372 | 0.378 | **0.367** | 0.372 | A4 EGARCH-N |

- There were no exact ties.
- **The selection is unstable: a different candidate wins in every fold.** In folds 1, 2 and 4 the top four candidates are within 0.01–0.02 QLIKE of each other.
- Fold 3 is the exception. Its validation block (the last 252 training origins before fold 3's scoring block) covers the 2020 crash period. There the asymmetric models' validation QLIKE is 2–3 times GARCH-t's, so GARCH-t is chosen and then scored on the calm fold-3 period.

## 3. Outer-fold scores, M window, primary mapping (1,008 origins)

| Model | RMSE | MAE | QLIKE | mean forecast |
|---|---|---|---|---|
| Ridge E0 | 0.014593 | **0.008342** | 0.8399 | 0.02196 |
| MLP D1 ensemble | 0.016340 | 0.009127 | 0.6536 | 0.02336 |
| B4 GARCH(1,1)-N | **0.014131** | 0.008752 | 0.4795 | 0.02501 |
| A1 GARCH-t | 0.014397 | 0.009235 | **0.4671** | 0.02678 |
| A2 GJR-N | 0.014315 | 0.008767 | 0.5532 | 0.02555 |
| A3 GJR-t | 0.014852 | 0.009167 | 0.5650 | 0.02675 |
| A4 EGARCH-N | 0.015409 | 0.008865 | 0.6631 | 0.02357 |
| A5 EGARCH-GED | 0.015345 | 0.008898 | 0.6703 | 0.02397 |
| **F3 selected** | 0.015928 | 0.009028 | 0.5833 | 0.02536 |

The mean target is 0.02524.

**QLIKE by fold:**

| Model | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| Ridge E0 | 0.770 | 1.757 | 0.444 | 0.389 |
| MLP D1 | 0.799 | 0.979 | 0.411 | 0.425 |
| B4 | 0.689 | 0.526 | 0.397 | 0.307 |
| A1 GARCH-t | 0.657 | 0.523 | 0.417 | 0.271 |
| A2 GJR-N | 0.603 | 0.933 | 0.370 | 0.308 |
| A3 GJR-t | 0.589 | 0.980 | 0.375 | 0.316 |
| A4 EGARCH-N | 0.677 | 1.331 | 0.365 | 0.279 |
| A5 EGARCH-GED | 0.657 | 1.383 | 0.369 | 0.272 |
| F3 selected | 0.657 (A5) | 0.980 (A3) | 0.417 (A1) | 0.279 (A4) |

**RMSE by fold:**

| Model | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| Ridge E0 | 0.02121 | 0.01453 | 0.00707 | 0.01186 |
| MLP D1 | 0.02163 | 0.01979 | 0.00699 | 0.01264 |
| B4 | 0.01975 | 0.01434 | 0.00762 | 0.01204 |
| F3 selected | 0.02104 | 0.01968 | 0.00782 | 0.01112 |

**Reading.**
- **Asymmetric models.** GJR and EGARCH beat B4 on QLIKE in the calmer folds 1, 3 and 4. They lose heavily in fold 2 (2020), where their forecasts react more strongly to negative shocks and overshoot the recovery; the EGARCH models' fold-2 QLIKE is 1.33–1.38 against B4's 0.53.
- **GARCH-t** is the only candidate with a lower pooled QLIKE than B4 (0.467 vs 0.480), and only descriptively: the DM test against B4 gives p = 0.27 at lag 10.
- **F3 selected.** Because selection picks a different model in each fold, and in fold 2 picks a GJR model just before 2020, "F3 selected" does worse than B4 on all three losses.

## 4. The primary family: 15 hypotheses × 4 bandwidths = 60 tests, Holm-corrected once

d = loss(first-named model) − loss(reference); a negative mean favours the first-named model. The mean loss difference is in the loss's own units: squared error is MSE, not RMSE.

The four lags are **bandwidth sensitivity checks of the same hypothesis**. All 60 p-values enter one Holm correction, and agreement across lags is not replication (decision 1).

| Hypothesis | Loss | mean loss diff. | favours | DM, lags 4/10/20/40 | raw p, lags 4/10/20/40 | Holm p, lags 4/10/20/40 | rejected at 5% (Holm) |
|---|---|---|---|---|---|---|---|
| C1 B4 vs Ridge E0 | squared error | −1.33×10⁻⁵ | B4 | −0.80 / −0.72 / −0.74 / −0.80 | 0.422 / 0.472 / 0.457 / 0.423 | 1 / 1 / 1 / 1 | none |
| C1 B4 vs Ridge E0 | absolute error | +4.1×10⁻⁴ | Ridge E0 | 1.64 / 1.65 / 1.84 / 2.05 | 0.101 / 0.099 / 0.066 / 0.040 | 1 / 1 / 1 / 1 | none |
| C1 B4 vs Ridge E0 | QLIKE | −0.360 | B4 | −1.98 / −1.80 / −1.76 / −1.77 | 0.047 / 0.072 / 0.078 / 0.077 | 1 / 1 / 1 / 1 | none |
| C2 B4 vs EWMA 0.94 | squared error | −8.0×10⁻⁵ | B4 | −2.90 / −2.24 / −1.83 / −1.47 | 0.004 / 0.025 / 0.067 / 0.141 | 0.222 / 1 / 1 / 1 | none |
| C2 B4 vs EWMA 0.94 | absolute error | −1.79×10⁻³ | B4 | −3.76 / −2.78 / −2.23 / −1.85 | <0.001 / 0.005 / 0.026 / 0.064 | **0.010** / 0.311 / 1 / 1 | **lag 4 only** |
| C2 B4 vs EWMA 0.94 | QLIKE | −0.052 | B4 | −1.73 / −1.47 / −1.40 / −1.34 | 0.084 / 0.141 / 0.161 / 0.180 | 1 / 1 / 1 / 1 | none |
| C3 F3-selected vs B4 | squared error | +5.4×10⁻⁵ | B4 | 1.83 / 1.44 / 1.31 / 1.29 | 0.067 / 0.151 / 0.189 / 0.197 | 1 / 1 / 1 / 1 | none |
| C3 F3-selected vs B4 | absolute error | +2.8×10⁻⁴ | B4 | 0.94 / 0.79 / 0.75 / 0.76 | 0.349 / 0.431 / 0.452 / 0.450 | 1 / 1 / 1 / 1 | none |
| C3 F3-selected vs B4 | QLIKE | +0.104 | B4 | 1.51 / 1.33 / 1.30 / 1.29 | 0.131 / 0.183 / 0.195 / 0.196 | 1 / 1 / 1 / 1 | none |
| C4 F3-selected vs Ridge E0 | squared error | +4.1×10⁻⁵ | Ridge E0 | 1.60 / 1.45 / 1.41 / 1.43 | 0.109 / 0.146 / 0.158 / 0.152 | 1 / 1 / 1 / 1 | none |
| C4 F3-selected vs Ridge E0 | absolute error | +6.9×10⁻⁴ | Ridge E0 | 2.22 / 2.04 / 1.98 / 2.02 | 0.026 / 0.041 / 0.048 / 0.043 | 1 / 1 / 1 / 1 | none |
| C4 F3-selected vs Ridge E0 | QLIKE | −0.257 | F3-selected | −2.11 / −1.95 / −1.92 / −1.93 | 0.035 / 0.051 / 0.055 / 0.054 | 1 / 1 / 1 / 1 | none |
| C5 F3-selected vs MLP D1 | squared error | −1.3×10⁻⁵ | F3-selected | −0.67 / −0.58 / −0.54 / −0.52 | 0.506 / 0.564 / 0.587 / 0.603 | 1 / 1 / 1 / 1 | none |
| C5 F3-selected vs MLP D1 | absolute error | −9.9×10⁻⁵ | F3-selected | −0.29 / −0.23 / −0.20 / −0.18 | 0.776 / 0.819 / 0.841 / 0.855 | 1 / 1 / 1 / 1 | none |
| C5 F3-selected vs MLP D1 | QLIKE | −0.070 | F3-selected | −1.38 / −1.27 / −1.23 / −1.18 | 0.167 / 0.203 / 0.217 / 0.239 | 1 / 1 / 1 / 1 | none |

All 60 comparisons are complete (4/4 folds), and none was "not estimable".

**Result.** After Holm, **one of the 60 tests rejects at 5%: C2, absolute error, HAC lag 4** (raw p = 0.00017, Holm p = 0.010). GARCH(1,1) has lower MAE than EWMA 0.94.
- The same hypothesis is not rejected at lags 10, 20 or 40 (Holm p 0.31, 1, 1). The evidence therefore depends on the bandwidth: it holds only under the shortest HAC window, so it should be reported as bandwidth-sensitive, not as robust.
- **No other hypothesis is rejected at any bandwidth.** In particular, after correction there is no evidence that:
  - GARCH(1,1) differs from Ridge E0 (C1);
  - the selected advanced model improves on GARCH(1,1) (C3);
  - it differs from Ridge E0 (C4) or from the MLP (C5).

## 5. Paired block-bootstrap intervals for C3–C5 (95%, 5,000 replicates, seed 42, within folds)

These intervals are pointwise and are not multiplicity-adjusted. The RMSE row is the RMSE difference. C1 and C2 are unchanged from the [F2 report](F2_results_report.md).

| Comparison | Loss | difference | block 5 | block 20 | block 60 |
|---|---|---|---|---|---|
| C3 | RMSE | +0.00180 | [0.00006, 0.00289] | [−0.00032, 0.00205] | [−0.00007, 0.00185] |
| C3 | MAE | +0.00028 | [−0.00031, 0.00078] | [−0.00039, 0.00056] | [−0.00025, 0.00046] |
| C3 | QLIKE | +0.104 | [−0.012, 0.248] | [−0.028, 0.266] | [0.030, 0.230] |
| C4 | RMSE | +0.00134 | [0.00005, 0.00292] | [−0.00003, 0.00227] | [0.00019, 0.00194] |
| C4 | MAE | +0.00069 | [0.00012, 0.00127] | [0.00007, 0.00109] | [0.00024, 0.00101] |
| C4 | QLIKE | −0.257 | [−0.532, −0.070] | [−0.542, −0.066] | [−0.487, −0.157] |
| C5 | RMSE | −0.00041 | [−0.00189, 0.00068] | [−0.00250, 0.00124] | [−0.00128, 0.00127] |
| C5 | MAE | −0.00010 | [−0.00084, 0.00050] | [−0.00111, 0.00077] | [−0.00058, 0.00081] |
| C5 | QLIKE | −0.070 | [−0.160, 0.035] | [−0.162, 0.055] | [−0.126, 0.076] |

The intervals agree in direction with §4:
- **C4:** Ridge is better on MAE and the selected model is better on QLIKE; both sets of intervals exclude zero at every block length, but the Holm-corrected DM tests do not reject.
- **C5:** every interval contains zero.

## 6. Mapping and window sensitivity (descriptive)

| Model | primary RMSE / MAE / QLIKE | secondary RMSE / MAE / QLIKE | L-window primary RMSE / MAE / QLIKE |
|---|---|---|---|
| A1 GARCH-t | 0.014397 / 0.009235 / 0.4671 | 0.014190 / 0.008550 / 0.5616 | 0.014589 / 0.009429 / 0.4632 |
| A2 GJR-N | 0.014315 / 0.008767 / 0.5532 | 0.014140 / 0.008463 / 0.6363 | 0.014346 / 0.008874 / 0.5337 |
| A3 GJR-t | 0.014852 / 0.009167 / 0.5650 | 0.014150 / 0.008533 / 0.7052 | 0.014955 / 0.009316 / 0.5484 |
| A4 EGARCH-N | 0.015409 / 0.008865 / 0.6631 | 0.015822 / 0.008872 / 0.7709 | 0.014732 / 0.008778 / 0.6027 |
| A5 EGARCH-GED | 0.015345 / 0.008898 / 0.6703 | 0.015848 / 0.008879 / 0.8309 | 0.014740 / 0.008855 / 0.6186 |
| F3 selected | 0.015928 / 0.009028 / 0.5833 | 0.015463 / 0.008601 / 0.7160 | (selection made on M only) |

- **Mapping.** As decision 3 predicts, the primary mapping wins on QLIKE for every model, and the secondary mapping wins on MAE for the GARCH and GJR models. With heavy-tailed innovations the Jensen gap is larger: the mean secondary/primary ratio is 0.87 for the t models, 0.90 for EGARCH-GED, and 0.92–0.93 for the Gaussian ones (0.92 for B4 in F2), so the t models' MAE and RMSE improve most under the secondary mapping.
- **Window.** The longer history L helps the EGARCH models (QLIKE 0.60–0.62 instead of 0.66–0.67) but does not change any ranking against B4.

## 7. Training-only estimates and diagnostics (M window, percent scale, robust s.e.)

| Model | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| A1 GARCH-t: α / β / ν | 0.181 / 0.797 / 5.07 | 0.208 / 0.773 / 5.10 | 0.200 / 0.787 / 5.17 | 0.200 / 0.785 / 5.50 |
| A1 persistence (half-life, sessions) | 0.979 (32) | 0.982 (37) | 0.986 (50) | 0.986 (48) |
| A2 GJR-N: α / γ / β | **0.000** / 0.307 / 0.796 | **0.000** / 0.366 / 0.773 | 0.081 / 0.294 / 0.740 | 0.070 / 0.293 / 0.749 |
| A3 GJR-t: α / γ / β / ν | **0.000** / 0.362 / 0.797 / 5.95 | **0.000** / 0.413 / 0.775 / 6.09 | 0.014 / 0.363 / 0.794 / 5.51 | 0.010 / 0.373 / 0.793 / 5.86 |
| A4 EGARCH-N: α / γ / β | 0.159 / −0.236 / 0.928 | 0.181 / −0.261 / 0.923 | 0.297 / −0.183 / 0.930 | 0.283 / −0.186 / 0.930 |
| A5 EGARCH-GED: α / γ / β / ν | 0.173 / −0.243 / 0.933 / 1.32 | 0.189 / −0.270 / 0.927 / 1.33 | 0.260 / −0.199 / 0.944 / 1.27 | 0.255 / −0.203 / 0.943 / 1.31 |

- **Leverage.** It is strong and stable. GJR's γ is 0.29–0.41 (s.e. ≈ 0.05–0.07); EGARCH's γ is −0.18 to −0.27 (s.e. ≈ 0.02–0.03).
- **α at zero.** In folds 1–2 the GJR models put **α on its lower bound of 0**: positive shocks do not raise next-day variance at all in the pre-2020 windows. This is a constraint boundary, not a failure. R5 flags only ν and λ, but it is reported here because robust standard errors at a boundary are not reliable.
- **Tails.** Student-t ν ≈ 5–6 and GED ν ≈ 1.3 (fatter-tailed than Gaussian, which is ν = 2) both point to heavy-tailed standardised residuals. **No ν is at a bound.**
- **Model fit.** Heavy-tailed, asymmetric models fit much better in-sample. In fold 4, AIC is 5,203 for GJR-t and 5,220 for EGARCH-GED, against 5,306 for GARCH-t and 5,367 for GJR-N; B4's log-likelihood is in `f2_results.json`. This in-sample advantage did not carry over to out-of-sample forecasting (§3–§4).
- **Residual diagnostics.** No candidate leaves remaining ARCH effects in any fold: Ljung–Box on z², lag 10, gives p ≥ 0.29, and ARCH-LM gives p ≥ 0.08. Ljung–Box on z gives p ≥ 0.36.
- **EGARCH simulation accuracy.** Across folds, the simulated E[Σσ²] stays within 1.3% of the exact value at individual origins, with no bias (mean z −0.12 to +0.06). The error in the primary RV5 forecast is ≤ 0.65%, an order of magnitude smaller than the differences between models.

The parameters, log-likelihoods, AIC/BIC, unconditional variances, all Ljung–Box lags, and the inner and L-window fits are in `results/tables/finance/f3_results.json`.

## 8. Interpretation and limitations

- **Main result.** On the development folds, none of the advanced GARCH-family candidates, nor the protocol's inner-validation selection of them, improves on Gaussian GARCH(1,1) in a way that survives the family-wise correction.
  - The selected model is descriptively worse than B4 on all three losses.
  - The only individual candidate that is descriptively better on QLIKE is GARCH-t, and that comparison is not in the family.
  - The only Holm rejection, C2's absolute error at lag 4, depends on the bandwidth.
- **Why the selection fails.** Selection on one 252-session validation block is noisy. Fold 3's validation block is the 2020 crash, and fold 2 chose a strongly asymmetric model just before 2020; in both cases the regime changed between validation and scoring. This is a development-sample observation about the protocol's selection rule. It is not grounds to change the rule, which is frozen (decision 4).
- **Not confirmatory.** These are exploratory development results (protocol: "repeated development analyses are exploratory"). With 252-session folds and overlapping 5-day targets the tests have limited power, and fold 2 dominates the pooled losses.
- **Mapping.** RMSE and MAE comparisons with Ridge and the MLP partly reflect the mapping (decision 3; §6).

## 9. Files

Committed (aggregate only, no dates and no per-origin values):
- `python/finance/f3_models.py`, `test_f3_synthetic.py`, `run_f3.py`
- `results/tables/finance/f3_python_synthetic.json`
- `results/tables/finance/f3_results.json`
- `docs/finance/protocol_clarifications.md` (CL-7 to CL-10)

Private (gitignored):
- `results/tables/finance/private/f3_forecasts.csv`, the dated per-origin forecasts of every candidate in M and L, primary and secondary, and of "F3 selected".

Reproduce:

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f3_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/run_f3.py
```

`run_f3.py` needs the private F2 forecasts, so run `python/finance/run_f2.py` first on a fresh checkout.

## 10. Researcher 1 review (12 Dec 2026, 18:03 IST; reviewed commit f4d44b0)

Researcher 1 accepts the conclusions of this report:

- The single Holm rejection (C2, absolute error, lag 4) is **bandwidth-sensitive**, not robust.
- There is **no robust evidence of advanced-model superiority** over Gaussian GARCH(1,1).
- The F3-selected model's deterioration against GARCH(1,1) is **descriptive**.
- GARCH-t's QLIKE improvement is **exploratory only**, outside the primary family.

The F3 selection rule and the 60-test family are unchanged. This section was added after the review; nothing above it was changed in substance, apart from noting the CL-7 to CL-10 acknowledgement in §1.

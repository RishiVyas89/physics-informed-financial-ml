# F4: GARCH-X with physics features on the development folds

Researcher 2, finance stream. Run 2026-12-12 on `research/financial-econometrics` under [F4_design.md](F4_design.md) revision 3, with the §3.2 timing convention confirmed before fitting. Revision 3 was committed (4e31ed7) and the synthetic validation (22a5aa4) before any real-data fit. Nothing in the design was changed after the fit.

## 1. Summary

1. **No physics GARCH-X improves 5-session volatility forecasts significantly** on any loss, against either Gaussian GARCH(1,1) (B4) or the conventional GARCH-X control (GX-RV). **None of the 72 family tests is rejected after Holm** (the smallest Holm p is 0.133).
2. **In sample, the Hurst and diffusion features carry real information.**
   - The Hurst δ is positive in all four folds (0.22–0.38, about 2–4 standard errors), with likelihood-ratio statistics against B4 of 8–22.
   - The diffusion δ is positive in all four folds, though smaller.
   - The conventional regressor (ln RV22) adds nothing beyond the GARCH terms: its LR is at most 3.0, and its δ is within one standard error of zero.
3. **Out of sample, the gains are mixed and depend on the loss.**
   - GX-H and GX-PE lower pooled QLIKE (0.463 and 0.467, against B4's 0.480), but **raise** MAE in every comparison with B4.
   - For GX-H vs B4 on MAE, the unadjusted p is 0.002 at lag 4; it is not significant after Holm.
   - None of these differences is significant after Holm, and the QLIKE differences are not significant even unadjusted.
4. **The pattern resembles F3's GARCH-t result.** The forecasts gain on QLIKE, which penalises under-prediction heavily, and lose on absolute error. It is descriptive, not evidence of physics-specific forecasting value.

## 2. Run integrity

- **Inputs.** The snapshot's SHA-256 is verified before parsing. The audited folds agree with the independent plan. The 1,008 origins and targets equal the Ridge E0 reference.
- **Timing (§3.2).**
  - The physics value for variance date t is recomputed from r[t−w .. t−1] and matches the stored row t to 2.8×10⁻¹⁵ (20 random rows per feature).
  - The RV regressor for date t is RV22_past at row t − 1.
  - The physics value for session 2990, needed only for fold 4's last origin, is computed from snapshot returns.
- **B4 reproduction (δ = 0; design §8).** In every fold:
  - Check 2: the log-likelihood at the archived parameters is identical (difference 0).
  - Check 3: the forecasts are within 3.3×10⁻¹⁶ of the archived F2 forecasts.
  - Check 4: the secondary mapping is identical, using B4's seed.
  - The start value is identical.
  - Check 1 (refitting with δ ≡ 0 from arch's own start) passes in folds 2–4 (parameters ≤ 4.2×10⁻⁵ relative; log-likelihood ≤ 5.1×10⁻⁸).
  - **In fold 1, check 1 fails its frozen parameter limit by a small margin:** the maximum relative parameter difference is 1.02×10⁻⁴, against a limit of 10⁻⁴. The log-likelihood part passes (4.2×10⁻⁷, against 10⁻⁶), and **F4's optimum is higher than arch's** by 4.2×10⁻⁷. The difference therefore comes from arch's looser stopping rule, not from a different model, and the GX fits do not depend on it: they start from, and are compared with, the archived B4 estimates. The limit was not loosened. The run records `b4_reproduction_all_folds: false`.
- **Fits.** All 32 GX fits (8 arms × 4 folds) succeeded from start S1. No retries, no δ at its bound, no α + β at its bound.
- **Numerical checks.**
  - Every overflow/underflow check passed.
  - The largest |z| in a scoring block is 7.9 (GX-PE, fold 3), below the extrapolation flag of 10.
  - No forecast falls below the QLIKE floor.
- **Mathematica independent refit** ([F4_real_refit.wl](../../mathematica/finance/F4_real_refit.wl); [compare_f4_mathematica.py](../../python/finance/compare_f4_mathematica.py)). Mathematica 13.0 refitted GX-H, GX-PE, GX-D and GX-RV in every fold, 16 fits in all, with its own alignment and standardisation:
  - Mathematica's optimum is never below Python's, and at most 7.2×10⁻¹⁰ above it in log-likelihood.
  - Parameters agree to 2.1×10⁻⁵ relative (δ to 4.2×10⁻⁶ absolute).
  - At Python's parameters, the two implementations agree on the log-likelihood to 4.5×10⁻¹³, on the forecasts to 4.0×10⁻¹⁵, and on the standardisation moments to 3.3×10⁻¹⁶.
  - One FindMinimum call (fold 2, GX-D) warned that it had not reached its 10⁻¹² tolerance. Its result still agrees with Python to 1.3×10⁻¹⁰ in log-likelihood.
- **Synthetic validation:** 28/28 checks pass (`f4_python_synthetic.json`).
- **Runtime:** 13 s in Python and 45 s in Mathematica.

## 3. Estimates (M window; sandwich standard errors)

| Arm | δ̂ by fold 1 / 2 / 3 / 4 (SE) | LR vs B4 by fold (df = 1) |
|---|---|---|
| GX-H (`hurst_abs_r_252`) | 0.25 (0.11) / 0.22 (0.10) / 0.38 (0.10) / 0.34 (0.10) | 9.9 / 8.4 / 22.4 / 21.2 |
| GX-PE (`pe_abs_r_252_m3`) | −0.07 (0.13) / −0.06 (0.12) / −0.18 (0.12) / −0.22 (0.10) | 0.6 / 0.5 / 3.8 / 8.0 |
| GX-D (`diff_centered_252`) | 0.21 (0.12) / 0.16 (0.11) / 0.28 (0.13) / 0.16 (0.14) | 6.2 / 4.1 / 10.4 / 3.9 |
| GX-RV (ln RV22) | −0.24 (0.34) / −0.26 (0.29) / −0.18 (0.38) / −0.21 (0.35) | 1.9 / 3.0 / 1.0 / 1.4 |

**Interpretation.** δ measures the change in the GARCH intercept per training standard deviation of the feature.
- **Hurst of |r| (positive δ).** When the volatility series has shown more long memory over the past year, the baseline variance level is higher.
- **Permutation entropy of |r| (negative δ, significant only in fold 4).** A more ordered (less random) volatility series goes with a higher baseline variance.
- **Diffusion exponent.** It behaves like Hurst but more weakly.
- **ln RV22.** It adds nothing once α x²ₜ₋₁ + β σ²ₜ₋₁ is present.

**Two caveats on the likelihood ratios.** They are in-sample, and their χ² p-values are approximate because the fits are quasi-maximum likelihood. All arms have persistence α + β of 0.93–0.97, close to B4's.

## 4. Forecast accuracy (1,008 origins; primary mapping, frozen-feature policy)

| Model | RMSE | MAE | QLIKE | QLIKE by fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|
| B4 GARCH(1,1) (comparator) | 0.014131 | 0.008752 | 0.4795 | 0.689 / 0.526 / 0.397 / 0.307 |
| GX-H | 0.014199 | 0.009072 | 0.4631 | 0.671 / 0.427 / 0.406 / 0.349 |
| GX-PE | 0.014287 | 0.009032 | 0.4668 | 0.693 / 0.503 / 0.410 / 0.260 |
| GX-D | 0.014136 | 0.008885 | 0.4871 | 0.702 / 0.486 / 0.461 / 0.300 |
| GX-RV (control) | 0.014229 | 0.008842 | 0.4862 | 0.689 / 0.555 / 0.395 / 0.306 |
| GX-ALL (descriptive) | 0.014178 | 0.009179 | 0.4461 | 0.673 / 0.425 / 0.415 / 0.272 |
| GX selected (training-only, descriptive) | 0.014421 | 0.008882 | 0.4788 | |
| Ridge E0 (reference) | 0.014593 | 0.008342 | 0.8399 | |
| MLP D1 ensemble (reference) | 0.016340 | 0.009127 | 0.6536 | |

No GX arm improves on B4's RMSE. The QLIKE gains of GX-H come mainly from fold 2 (the 2020 fold: 0.427 against 0.526); in folds 3 and 4, GX-H is worse than B4.

## 5. The 72-test primary family (HAC DM; Holm once over all 72)

d = loss(GX) − loss(reference); a negative value favours the GX arm. Each row gives the p-values at lags 4 / 10 / 20 / 40.

| Hypothesis | Loss | mean d | unadjusted p | Holm p |
|---|---|---|---|---|
| GX-H vs B4 | squared error | +1.9×10⁻⁶ | 0.510 / 0.517 / 0.459 / 0.402 | 1 / 1 / 1 / 1 |
| | absolute error | +3.2×10⁻⁴ | 0.002 / 0.007 / 0.018 / 0.037 | 0.133 / 0.506 / 1 / 1 |
| | QLIKE | −0.0165 | 0.417 / 0.446 / 0.443 / 0.438 | 1 |
| GX-PE vs B4 | squared error | +4.4×10⁻⁶ | 0.101 / 0.136 / 0.154 / 0.177 | 1 |
| | absolute error | +2.8×10⁻⁴ | 0.028 / 0.059 / 0.080 / 0.113 | 1 |
| | QLIKE | −0.0128 | 0.385 / 0.413 / 0.397 / 0.327 | 1 |
| GX-D vs B4 | squared error | +1.5×10⁻⁷ | 0.912 / 0.921 / 0.922 / 0.912 | 1 |
| | absolute error | +1.3×10⁻⁴ | 0.074 / 0.140 / 0.190 / 0.217 | 1 |
| | QLIKE | +0.0076 | 0.625 / 0.650 / 0.642 / 0.604 | 1 |
| GX-H vs GX-RV | squared error | −8.3×10⁻⁷ | 0.896 / 0.902 / 0.889 / 0.859 | 1 |
| | absolute error | +2.3×10⁻⁴ | 0.060 / 0.107 / 0.150 / 0.190 | 1 |
| | QLIKE | −0.0232 | 0.350 / 0.380 / 0.367 / 0.361 | 1 |
| GX-PE vs GX-RV | squared error | +1.7×10⁻⁶ | 0.740 / 0.765 / 0.756 / 0.727 | 1 |
| | absolute error | +1.9×10⁻⁴ | 0.165 / 0.238 / 0.282 / 0.332 | 1 |
| | QLIKE | −0.0194 | 0.223 / 0.252 / 0.235 / 0.173 | 1 |
| GX-D vs GX-RV | squared error | −2.6×10⁻⁶ | 0.584 / 0.619 / 0.591 / 0.497 | 1 |
| | absolute error | +4.3×10⁻⁵ | 0.652 / 0.711 / 0.744 / 0.758 | 1 |
| | QLIKE | +0.0009 | 0.960 / 0.963 / 0.962 / 0.959 | 1 |

**Result: 0 of 72 tests are rejected at 5% after Holm.**
- **Absolute error.** The smallest unadjusted p-values (GX-H vs B4) *favour B4*: GX-H's MAE is worse.
- **Bootstrap intervals (block length 20).** For GX-H vs B4 and GX-PE vs B4, the MAE intervals exclude zero on the side of B4 (GX worse), and every QLIKE interval contains zero. All intervals are in `f4_results.json`.

## 6. Descriptive results (not in the family; unadjusted, HAC lag 10)

- **GX-RV vs B4.** No gain on any loss: QLIKE +0.0067 (p = 0.30), MAE +9×10⁻⁵ (p = 0.14).
- **GX-ALL (all three physics features).** It has the lowest pooled QLIKE (0.446 against 0.480; p = 0.16 against B4), but MAE is worse (+4.3×10⁻⁴; p = 0.008).
  - **Leave-one-out.** Dropping entropy raises QLIKE (+0.023; p = 0.007), while dropping Hurst or diffusion changes little. Once Hurst is present, the entropy feature's contribution in the joint model is the most distinct.
- **Mean-reversion sensitivity** (z := 0 for h ≥ 2). It lowers MAE for GX-H, GX-PE and GX-D (p = 0.001, 0.002 and 0.028) and leaves QLIKE essentially unchanged. The choice of future-feature policy therefore matters for absolute error.
- **Secondary mapping** (Monte Carlo E[√Σr²]). As in F2/F3, it gives lower MAE and higher QLIKE for every arm. GX-ALL still has the lowest QLIKE, but GX-PE moves ahead of GX-H and GX-D ahead of GX-RV.
- **Training-only selection over all 16 features.**
  - Selected: fold 1 `hurst_r_504`; folds 2 and 3 `hurst_abs_r_252`; fold 4 `diff_raw_504`.
  - Pooled QLIKE 0.479, the same as B4 (p = 0.98).
  - A Hurst feature is chosen in three of the four folds.
- **Against the ML references.** Every GX arm has lower QLIKE than Ridge E0 and the MLP (p ≈ 0.07–0.09 against Ridge, ≈ 0.01–0.02 against the MLP) and higher MAE than Ridge. The information timing is not exactly matched with ML (design §3.2): F4 uses one more session of physics information.

## 7. Size of the frozen-feature approximation (training dates only)

For each fitted arm, the factor |e^{δ̂(zₜ₊₅ − zₜ₊₁)} − 1| measures how much freezing the feature can misstate the intercept at the 5-step horizon:

| Arm | median | 95th percentile | maximum (worst fold) |
|---|---|---|---|
| GX-H | 0.06–0.07 | 0.18–0.21 | 0.42 |
| GX-PE | 0.01–0.03 | 0.04–0.11 | 0.26 |
| GX-D | 0.01–0.03 | 0.08–0.17 | 0.64 |
| GX-RV | 0.03–0.04 | 0.13–0.22 | 0.58 |

**These are not negligible for the intercept itself**, so the frozen path is an approximation, as design §4 states. The intercept is a small part of each step's variance, however: the share ω/σ² is roughly 1 − (α + β) ≈ 3–7%. This matches the descriptive finding that the frozen and reverting policies differ mainly in MAE, not QLIKE.

## 8. Conclusions for F6

- **Confirmatory:** within the prespecified 72-test family, **there is no evidence that a single physics feature in the GARCH variance intercept improves 5-session volatility forecasts** over Gaussian GARCH(1,1) or over an equally flexible conventional GARCH-X.
- **Descriptive:** the Hurst exponent of |r| is a stable, significant in-sample variance shifter across all folds, and a conventional realised-volatility regressor is not. Out of sample, this information does not translate into lower forecast error. The physics arms trade lower QLIKE for higher absolute error, much like F3's GARCH-t.
- **Feature choice.** The features were prespecified before fitting but not independently of earlier development findings (design §5, F1 disclosure). The training-only 16-feature selection gives no gain.

**Limitations.**
- Only the 1,008 development origins are used.
- The QMLE likelihood ratios are in-sample.
- The fold-1 parameter-reproduction limit was missed by 2% of its value (§2).
- The ML comparisons are not exactly information-matched.
- The frozen-feature policy is an approximation, and its alternative changes MAE.

## 9. Files

Committed (aggregate only):
- `python/finance/f4_models.py`, `test_f4_synthetic.py`, `run_f4.py`, `compare_f4_mathematica.py`, `verify_f4_timing.py`
- `mathematica/finance/F4_real_refit.wl`
- `results/tables/finance/f4_results.json`, `f4_python_synthetic.json`, `f4_mathematica_real.json`, `f4_crosscheck.json`, `f4_feature_timing.json`

Private (gitignored):
- `results/tables/finance/private/f4_forecasts.csv`
- `f4_mathematica_input.json`
- `f4_mathematica_forecasts.json`

Reproduce (requires the private F2 outputs and the D1 forecasts):

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f4_synthetic.py
```

```powershell
.\.venv-finance\Scripts\python.exe python/finance/run_f4.py
```

```powershell
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F4_real_refit.wl
```

```powershell
.\.venv-finance\Scripts\python.exe python/finance/compare_f4_mathematica.py
```

## 10. Researcher 1 review (12 Dec 2026, 20:20 IST; reviewed commit 56abc38)

Researcher 1 accepts F4 as computationally complete, with the documented validation exception. He asked that the following six points be kept in the final synthesis. This section was added after the review, and nothing above it was changed.

1. **None of the 72 F4 tests is rejected after Holm.** There is no established incremental forecasting benefit against either B4 or GX-RV.
2. **The positive |r|-Hurst coefficient in all four folds is an in-sample association only.** It does not establish causality, genuine long-range memory or incremental forecasting value.
3. **GX-ALL has the lowest descriptive pooled QLIKE**: 0.4461, against B4's 0.4795, i.e. 6.96% lower. (Researcher 1's message says "approximately 6.97%"; the value computed from `f4_results.json` is 6.962%.) It worsens RMSE (+0.3%) and MAE (+4.9%), and it remains exploratory.
4. **The fold-specific results differ.** GX-H's QLIKE improvement over B4 is concentrated mainly in fold 2 (−0.099, against −0.019 in fold 1 and +0.009 and +0.043 in folds 3 and 4). GX-PE's largest improvement is in fold 4 (−0.046; −0.023 in fold 2; worse than B4 in folds 1 and 3).
5. **The fold-1 B4 parameter-reproduction exception (§2) is accepted** without loosening the frozen tolerance and without rerunning F4. `b4_reproduction_all_folds: false` and the Mathematica FindMinimum warning for GX-D in fold 2 are kept as recorded.
6. **F4 is a prespecified exploratory development experiment, not independent confirmatory evidence.** Its features were prespecified but not independent of earlier development findings (design §5), and it uses development data that both streams have analysed repeatedly.

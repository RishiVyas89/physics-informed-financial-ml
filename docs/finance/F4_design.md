# F4 design: GARCH-X with physics features (revision 2, for review; nothing fitted)

Researcher 2, finance stream. Revision 1 was committed in e8fba42 (12 Dec 2026, 18:00 IST). This is revision 2, after Researcher 1's review of 12 Dec 2026, 18:03 IST. That review asked for:
- Gaussian GARCH(1,1) as the primary comparator;
- a compact, scientifically motivated design;
- explicit positivity constraints;
- leakage prevention;
- matched ablations;
- a prespecified treatment of unknown future features.

**Status:** no F4 code exists, no GARCH-X has been fitted, and no physics feature has been scored against any F4 outcome. **No real-data fitting until Researcher 1 approves this design.**

## 1. Question and comparator

Does a physics feature in the variance equation improve 5-session volatility forecasts over **Gaussian GARCH(1,1) (B4)**, the protocol's conventional reference?

- **Why B4.** F3 found no robust evidence that any advanced model beats it.
- **Why GARCH-X.** It tests whether the information Researcher 1 found numerically useful in the ML models carries over to a parsimonious, interpretable volatility model.

## 2. Model and positivity constraints

  σ²ₜ = ω · exp(δ′zₜ₋₁) + α ε²ₜ₋₁ + β σ²ₜ₋₁   (Gaussian QMLE, zero mean, on 100·r)

**Explicit constraints.** They hold for every real feature value, in sample and out of sample:

| Parameter | Constraint | How enforced |
|---|---|---|
| ω | ω > 0 | estimated as ln ω (unconstrained) |
| α, β | α ≥ 0, β ≥ 0, α + β ≤ 1 − 10⁻⁶ | box bounds plus a linear constraint, as B4 |
| δ | \|δ\| ≤ 3 per feature | box bound; a δ at the bound is flagged (as R5), not a failure |
| σ²ₜ | σ²ₜ ≥ ω e^{−3\|zₜ₋₁\|} > 0 | follows from the above for any finite z; no floor or clipping needed |

- **Nesting.** δ = 0 gives B4 exactly.
- **Rejected alternative.** A linear intercept ω + δ′x needs a data-dependent constraint, which a scoring-block feature value can violate.
- **Not proposed: EGARCH-X.** F3 found no evidence that the EGARCH base beats B4, and this keeps the design compact.

## 3. Leakage prevention

| Risk | Rule |
|---|---|
| Feature timing | σ²ₜ uses feature row t − 1 only. `hurst_*` at row p uses r[p−w+1 .. p]; `pe_*` and `diff_*` use r[p−w .. p−1] (lag = 1 in the feature code). Both are in F_{t−1}. The forecast at origin t uses feature rows ≤ t, as for returns. |
| Future features | No realised future feature value is ever used in a forecast (§4). |
| Standardisation | zₚ = (xₚ − m)/s, with m and s taken from rows P₀ .. P_T + 4 of the window being fitted (inner or outer), then frozen. Scoring-block values never enter m or s. |
| Estimation | Training-only M window (P₀ .. P_T + 5) per fold, the same as B4. Parameters are frozen through each scoring block; state updates use observed rₚ and zₚ₋₁ (purge sessions included). The L window is not used: features are missing before positions 231/483. |
| Feature choice | Fixed in §5 before any F4 fit. **F1 full-development correlations are not used** to choose, rank, transform or drop features, and neither is any statistic that touches scoring blocks. |
| Data scope | The checksummed development snapshot only (ending 2023-03-21). The original test period is never accessed, and the D0–D6 results are read-only. Dated per-origin forecasts go to `results/tables/finance/private/` only. |
| Start value | σ²₀ = ω + (α + β)·backcast, i.e. the B4 rule at z = 0. Row P₀ − 1 is never needed. |

Checked in the snapshot (counts only): all 16 features are finite at every session from position 483 = P₀, including the purge sessions.

## 4. Unknown future physics features (prespecified)

For h ≥ 2, E[σ²ₜ₊ₕ | Fₜ] needs zₜ₊ₕ₋₁, which is unknown at t.

- **Primary: freeze.** zₜ₊ₕ₋₁ := zₜ for h = 2..5, so

  σ²ₜ₊ₕ = ω e^{δ′zₜ} + (α + β) σ²ₜ₊ₕ₋₁.

  The path is analytic, and the forecast mapping √Σₕ E[σ²ₜ₊ₕ] is unchanged from F2/F3. The motivation is construction: each feature summarises a 252-session window, and four steps ahead change at most 4 of the 252 inputs.
- **Sensitivity (descriptive): training-mean reversion.** zₜ₊ₕ₋₁ := 0 for h ≥ 2. Under both policies h = 1 is identical.
- **Diagnostic, training rows only:** the distribution of |zₜ₊₄ − zₜ|, which measures the error that freezing could cause.
- **Not allowed:** realised future features, or a feature forecasting model tuned on scoring performance.

## 5. Features (fixed a priori)

One feature per physics family, chosen by a written rule that uses no outcome data:

| Model | Feature | Rule |
|---|---|---|
| GX-H | `hurst_abs_r_252` | the \|r\| version (the target is a magnitude); the 252 window (more responsive, earlier available) |
| GX-PE | `pe_abs_r_252_m3` | \|r\|, 252; order 3 (6 ordinal patterns are estimable from 252 observations, 24 are not) |
| GX-D | `diff_centered_252` | there is no \|r\| version; the centred version removes drift; 252 |

**Disclosure.** Both researchers have seen F1, where only the entropy of |r| (GX-PE's feature) survived its full-development intervals, and F1's own fold-1 training-only correlation for it was only −0.08. All three families are kept regardless, so F1 neither adds nor removes a family.

**Secondary, descriptive:** per-fold training-only selection over all 16 features by inner-validation QLIKE (the F3 procedure). It is not tested.

## 6. Matched ablations

Every arm uses the same fold, M window, estimator, constraints, start rule, filtering, feature policy, forecast mapping and evaluation origins. Only the variance regressor differs.

| Arm | Regressor | Role |
|---|---|---|
| B4 | none (δ = 0) | **primary comparator**: the committed F2 forecasts, which the F4 code must reproduce with δ fixed at 0 |
| GX-H, GX-PE, GX-D | one physics feature | the treatment |
| GX-RV | standardised ln RV22_past, same timing (row t − 1) and freeze policy | **conventional control**: does a physics gain exceed what *any* extra realised-volatility regressor gives? This mirrors the ML stream's conventional-versus-physics comparison |
| GX-ALL | all three physics features | joint effect; leave-one-out drops relative to GX-ALL are reported |

## 7. Inference

- **Primary F4 family (new; the closed 60-test family is not reopened):** GX-H, GX-PE and GX-D vs B4 × {squared error, absolute error, QLIKE} × HAC lags {4, 10, 20, 40} = **36 tests, one Holm correction.**
  - The tests use the reused `dm_test`, block bootstrap (5,000 replicates, seed 42, blocks 5/20/60), R1–R5 and R4.
  - The four lags are bandwidth checks of 9 hypotheses, as in decision 1.
- **Descriptive only:** GX-k vs GX-RV; GX-ALL and the leave-one-out drops; the mean-reversion sensitivity; the secondary mapping; per-fold δ̂ with sandwich standard errors and log-likelihood gains; the §5 secondary selection; the GX models vs Ridge E0 and the MLP.

## 8. Validation before any real fit

All checks are on synthetic data:
- δ = 0 reproduces arch's B4 (parameters, likelihood, forecasts);
- δ is recovered from a simulated GARCH-X with a bounded AR(1) feature;
- σ² stays positive under extreme z;
- changing returns or features after t leaves the forecast at t unchanged;
- standardisation moments come from training rows only;
- the analytic path matches Monte Carlo under the frozen feature.

Then, per real fold, a Mathematica GARCH-X refit as the independent check (arch has no exogenous variance terms).

## 9. Decisions requested

1. The model and constraints (§2), with B4 as the primary comparator.
2. The leakage rules (§3) and the future-feature policy (§4).
3. The feature rule and its disclosure (§5).
4. The ablation arms, including the GX-RV conventional control (§6).
5. The 36-test F4 family (§7).

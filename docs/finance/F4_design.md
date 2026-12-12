# F4 design: GARCH-X with physics features (for review; nothing fitted)

Researcher 2, finance stream, 2026-12-12. **Status: proposal for Researcher 1's review.**

This document only proposes a design. No F4 code exists, no GARCH-X model has been fitted, and no physics feature has been scored against any F4 outcome. Protocol v1.0 asks for a separate design review here (`physics_F4`: "positive link or log-variance GARCH-X, frozen policy for unobservable future features, no realised future features"). Everything below is to be approved, changed or rejected before any implementation, and it will become protocol v1.1 or an F4 addendum.

## 1. Question

Does adding a physics feature to the conditional-variance equation improve 5-session volatility forecasts compared with the **same conventional model without it**? This is the econometric counterpart of Researcher 1's physics-augmentation experiments, which found numerical but not statistically significant gains.

## 2. Model: positivity-safe GARCH-X (primary)

The base model is B4, Gaussian GARCH(1,1) QMLE, which is the protocol's conventional reference and the best F2 model. F3 found no advanced specification that beats it (C3 not rejected). The proposed model adds a feature through the intercept:

  σ²ₜ = ω · exp(δ′ zₜ₋₁) + α ε²ₜ₋₁ + β σ²ₜ₋₁

with ω > 0, α ≥ 0, β ≥ 0 and α + β < 1, the same constraints as B4. δ is unrestricted in sign.

- **Positivity holds for every δ and every feature value,** in sample and out of sample. The exponential link keeps the intercept strictly positive, so no data-dependent constraint is needed.
- **Nested.** δ = 0 gives B4 exactly, with the same likelihood, start value and forecasts. The comparison in §6 is therefore against the equivalent conventional model, and the implementation can be checked by refitting with δ fixed at 0, which must reproduce B4 to rounding.
- **Bounded influence.** All candidate features are bounded by construction:
  - permutation entropy lies in [0, 1];
  - DFA Hurst exponents and diffusion exponents lie in narrow ranges.

  With z standardised (§3) and |δ| ≤ 3 (a bound flagged like ν in R5), the intercept stays within a known finite multiple of ω. Persistence α + β is unchanged by the feature, and the long-run variance is E[ω exp(δ′z)] / (1 − α − β).
- **Options considered and not proposed as primary:**
  - *Linear additive* ω + δ′xₜ₋₁ needs the constraint ω + δ′x ≥ 0 over the training range only. A feature value outside that range in a scoring block could make the variance negative, so it is rejected.
  - *Log-variance* (EGARCH-X): ln σ²ₜ = ω + δ′zₜ₋₁ + α(|zₜ₋₁| − E|z|) + γzₜ₋₁ + β ln σ²ₜ₋₁ is naturally positive. It needs the simulation path for multi-step forecasts, and its base model (A4) was not better than B4 in F3. **Question for review:** include it as a secondary, descriptive extension, or drop it? The default is to drop it, to keep F4 small.

**Innovations.** Gaussian QMLE, as B4, so that the only difference from B4 is the feature. A t-innovation GARCH-X is not proposed.

## 3. Information timing

| Quantity | Uses | Known at |
|---|---|---|
| `hurst_*` at row p | returns r[p − w + 1 .. p] (rolling window ending at p, `build_hurst_features.py`) | end of session p |
| `pe_*`, `diff_*` at row p | returns r[p − w .. p − 1] (lag = 1, `permutation_entropy.py`, `diffusion_scaling.py`) | end of session p − 1 |
| σ²ₚ (variance of r[p]) | zₚ₋₁, εₚ₋₁, σ²ₚ₋₁ | end of session p − 1 |

So σ²ₚ uses the feature row p − 1, which is in F_{p−1} for every family; the PE and diffusion features are one further session stale. The forecast at origin t uses feature rows ≤ t only, which is the same rule as for returns.

- **Availability.** In the snapshot every feature is finite at every session from position 483 (= P₀) onwards, including the purge sessions 2429–2433 (checked: counts only, no values inspected). The 252-window features start at 231 and the 504-window features at 483.
- **Estimation window.** M only (P₀ .. P_T + 5), as the F2/F3 primary. The L window is not available for GARCH-X: features are missing before 231 or 483, and a model whose regressor switches on part-way through the sample is not the same model. The M-versus-ML information-set note in protocol v1.0 still applies.
- **Start value.** σ²₀ = ω + (α + β) · backcast, the B4 convention evaluated at z = 0. The training-mean value of the standardised feature makes this identical to B4 when δ = 0. The feature term starts at the second session of the window. This also avoids using row P₀ − 1, where the 504-window features are missing.
- **Standardisation, training-only.** zₚ = (xₚ − m) / s, where m and s are the mean and standard deviation of the feature over the rows that enter the likelihood as lags, P₀ .. P_T + 4. They are computed separately for the inner window (selection, §5B) and the outer window (scoring), and frozen afterwards. Scoring-block feature values never enter m or s.
- **Filtering.** As in F2: frozen parameters, recursion through every session (purge gaps included) with the observed rₚ and zₚ₋₁.

## 4. Future feature values in 5-step forecasts

E[σ²ₜ₊ₕ | Fₜ] for h ≥ 2 needs zₜ₊ₕ₋₁, which is not known at t. Realised future features are never used: that would be an oracle forecast.

**Primary policy: persistence (freeze).** zₜ₊ₕ₋₁ := zₜ for h = 2..5, giving

  σ²ₜ₊₁ = ω e^{δ′zₜ} + α ε²ₜ + β σ²ₜ,  σ²ₜ₊ₕ = ω e^{δ′zₜ} + (α + β) σ²ₜ₊ₕ₋₁ (h ≥ 2).

The forecast is then exactly analytic, so no simulation is needed, and the primary mapping √Σₕ E[σ²ₜ₊ₕ] is unchanged from F2.

- **Justification from construction, not from outcomes.** Each feature is a statistic of a 252- or 504-session window. Moving four sessions ahead replaces at most 4 of 252 (1.6%) or 4 of 504 (0.8%) observations, so the feature is close to a martingale on this horizon.
- **Check.** The size of the freeze error is a property of the feature alone and can be checked on the training window: the mean and 99th percentile of |zₜ₊₄ − zₜ| over training rows, reported per fold. This is a diagnostic, not a selection criterion.

**Secondary policy (sensitivity, descriptive): reversion to the training mean**, zₜ₊ₕ₋₁ := 0 for h ≥ 2. The two policies bound the plausible range. Under either policy only steps 2–5 of the path change, and h = 1 is identical.

**Not allowed:** an AR or other model for the feature whose parameters are tuned on scoring-block performance; and realised future zₜ₊ₕ₋₁.

## 5. Feature choice

**A. Primary: a priori, three single-feature models, one per physics family.** The choice is made by a written rule, before any F4 fit, that uses no outcome data:

| Model | Feature | Rule |
|---|---|---|
| GX-H | `hurst_abs_r_252` | the \|r\| version, because the target is a magnitude (volatility); the shorter 252 window for responsiveness and earlier availability |
| GX-PE | `pe_abs_r_252_m3` | the \|r\| version and the 252 window as above; order 3, because 3! = 6 ordinal patterns are estimated far more reliably from 252 observations than 4! = 24 |
| GX-D | `diff_centered_252` | there is no \|r\| version of the diffusion feature; the centred version removes drift, so the exponent describes fluctuations; the 252 window as above |

- **Disclosure.** F1 computed full-development correlations of all 16 features with volatility, and both researchers have seen them. The only relationship that survived its intervals was the permutation entropy of |r| (F1 §8). GX-PE is that same feature. It is included because the rule above selects it, not because of F1. To prevent F1 from acting as a selection device:
  - **all three families are included, and none is dropped, ranked or replaced** on the basis of F1;
  - the rule picks the same 252-window, low-order, |r| variant in every family;
  - F1's own fold-1 training-only correlation for this feature was only −0.08, which F1 flagged as a warning, not as support.
- **Question for review:** whether Researcher 1 accepts this rule, or prefers another one fixed now.

**B. Secondary: training-only selection inside each fold (descriptive).** In each fold, select one of the 16 features by inner-validation QLIKE, with exactly the F3 procedure:
- inner window P₀ .. inner P_T + 5 and the 252 validation origins;
- exact ties broken by the lower feature-list position;
- rules R1–R3 for failures.

The selected feature's GARCH-X is then refitted on the outer window and scored. This is reported, not tested in the F4 family, because selection over 16 features adds variance that §6's tests are not designed for.

**Not done:** any use of F1 full-development correlations, or of any statistic computed over scoring blocks, to choose, rank, transform or exclude features.

## 6. Comparison and inference

- **The equivalent conventional model is B4**, i.e. the same model with δ = 0, the same window, start value, estimator, filtering and mapping. Its forecasts are the committed F2 forecasts; the implementation must reproduce them when δ is fixed at 0.
- **F4 family (a new family, separate from the closed 60-test family).** GX-H, GX-PE and GX-D against B4 × {squared error, absolute error, QLIKE} × HAC lags {4, 10, 20, 40} = **36 tests with one Holm correction.** The same reused `dm_test`, block bootstrap (5,000 replicates, seed 42, blocks 5/20/60), orientation and R4 apply, and the bandwidth-sensitivity reading of decision 1 holds: 9 distinct hypotheses. The closed F2/F3 family is not reopened.
- **Descriptive only:**
  - in-sample per fold: δ̂ with robust (sandwich) standard errors, Wald z, and the log-likelihood gain over B4. QMLE likelihood-ratio statistics are not χ² under misspecification and are not used as tests;
  - the freeze versus mean-reversion policy (§4);
  - the secondary mapping;
  - option 5B (training-only selection);
  - each GX model against Ridge E0 and the MLP, to set the F4 gains next to Researcher 1's physics-augmentation results.

## 7. Estimation and implementation plan (after approval)

- **Estimation code.** arch has no exogenous variance regressors, so GARCH-X is estimated with the project's own code (`garch_core` recursion plus the exponential intercept): Gaussian QMLE by bounded L-BFGS-B / SLSQP on (ω, α, β, δ).
  - Starting values: the fold's B4 estimates with δ = 0, then the CL-2 retries with δ = 0.
  - Robust standard errors: Bollerslev–Wooldridge sandwich with numerical scores.
  - R1–R5 apply; |δ| = 3 is a flagged bound.
- **Synthetic validation before any real fit:**
  - δ = 0 reproduces arch's B4 (parameters, likelihood, forecasts);
  - recovery of δ from simulated GARCH-X with a bounded AR(1) feature;
  - positivity under extreme feature values;
  - no look-ahead in returns or features;
  - the training-only standardisation;
  - the analytic 5-step path under both feature policies against Monte Carlo with the feature frozen;
  - the selection procedure for 5B.
- **Independent check:** a Mathematica GARCH-X refit for every fold (parameters, likelihood and forecasts), as for B4 in F2. There is no package reference to compare against here, so this check is essential.
- **Outputs:** aggregate tables are committed; dated per-origin forecasts stay in `results/tables/finance/private/`.

## 8. Decisions requested from Researcher 1

1. Primary model: exponential-intercept GARCH-X on B4 (§2). Include the EGARCH-X secondary, or drop it?
2. Information timing and training-only standardisation (§3).
3. Future-feature policy: freeze as primary, mean reversion as sensitivity (§4).
4. Feature rule A (GX-H, GX-PE, GX-D) as primary, and B (training-only selection over 16 features) as secondary (§5). Is the disclosure about F1 adequate?
5. The F4 family: 36 tests, one Holm correction, separate from the closed 60 (§6).
6. The bound |δ| ≤ 3 as a flagged bound.

# F4 design: GARCH-X with physics features (revision 3; frozen before any real-data fit)

Researcher 2, finance stream.

| Revision | Commit | Status |
|---|---|---|
| 1 | e8fba42 (12 Dec 2026, 18:00 IST) | proposal |
| 2 | 123a0e8 | reviewed by Researcher 1 on 12 Dec 2026, 19:48 IST: approved with amendments 1–7 |
| 3 | this file | amendments 1–7 incorporated; feature timing verified (§3.1); numerics frozen (§8) |

**Status:** no GARCH-X has been fitted to real data, and no physics feature has been scored against any F4 outcome. Revision 3 is committed before the first real-data fit. **The feature timing in the snapshot differs from what revision 2 stated (§3.1).** The §3.2 convention ("proposed timing") was confirmed through Researcher 2 on 12 Dec 2026, after commit 22a5aa4 and before any real-data F4 fit; the ML-matched alternative was not chosen.

## 1. Question and comparator

Does a physics feature in the variance equation improve 5-session volatility forecasts over **Gaussian GARCH(1,1) (B4)**, and over an equally flexible GARCH-X that uses a conventional realised-volatility regressor instead (**GX-RV**)?

- **B4** is the protocol's conventional reference; F3 found no robust evidence that any advanced model beats it.
- **GX-RV** answers the sharper question: is any gain specific to the physics information, or would any extra volatility regressor give it?

## 2. Model and positivity constraints (approved)

  σ²ₜ = ω · exp(δ′zₜ) + α x²ₜ₋₁ + β σ²ₜ₋₁   (Gaussian QMLE, zero mean, x = 100·r)

zₜ is the standardised regressor *for* session t, which must be known at the end of session t − 1 (§3).

| Parameter | Constraint (enforced as box bounds and one linear constraint, exactly as arch imposes them on B4) |
|---|---|
| ω | 10⁻⁸·v ≤ ω ≤ 10·v, with v = mean(x²) over the estimation window (arch's B4 bounds); so ω > 0 |
| α, β | 0 ≤ α ≤ 1, 0 ≤ β ≤ 1, α + β ≤ 1 (arch's B4 constraint) |
| δⱼ | −3 ≤ δⱼ ≤ 3 for each regressor |
| σ²ₜ | σ²ₜ ≥ ω·e^{−3Σⱼ\|zⱼₜ\|} > 0 for every finite z: positivity holds in and out of sample, with no floor or clipping |

- **Nesting.** δ = 0 gives B4 exactly: the same recursion, start value, bounds and linear constraint.
- **Change from revision 2.** Revision 2 estimated ln ω. Revision 3 uses ω with arch's box bounds instead, so that δ = 0 reproduces B4 under identical constraints (amendment 7). Positivity is unaffected, because the lower bound on ω is strictly positive.
- **Not proposed:** a linear intercept ω + δ′x (its positivity constraint depends on the data, and a scoring-block value can violate it), or EGARCH-X.

## 3. Information timing and leakage prevention

### 3.1 Verified feature timing in the snapshot (amendment 6)

**Lineage.** The snapshot `ml_dataset_v1_all_physics_dev.csv` is built in three steps:

1. `build_hurst_features.py` computes Hurst over a trailing window **ending at the row's own session** (unlagged), writing `ml_dataset_v1_hurst.csv`.
2. `walk_forward_physics_combined.py` merges it with the permutation-entropy file, after `hurst[ALL_HURST].shift(1)` ("Align Hurst to the past-only convention"). The permutation-entropy features are built lagged (`rolling_permutation_entropy(..., lag=1)`).
3. `build_diffusion_features.py` adds the diffusion features, also built lagged (`LAG = 1`), and writes the snapshot.

**Empirical check** ([verify_f4_timing.py](../../python/finance/verify_f4_timing.py); output `results/tables/finance/f4_feature_timing.json`). The script verifies the SHA-256, then recomputes all 16 features at 121 rows (positions 600–2989) from the snapshot's own returns, using the project's feature functions with the builders' settings. It tries two windows:
- lag 0: r[p−w+1 .. p];
- lag 1: r[p−w .. p−1].

| Family | Features | Stored value matches lag 1 (max \|dev\|) | Matches lag 0? (max \|dev\|) | Stored lag |
|---|---|---|---|---|
| DFA Hurst | 4 | yes (≤ 2.4×10⁻¹⁵) | no (0.028–0.070) | **1** |
| Permutation entropy | 8 | yes (≤ 1.2×10⁻¹⁶) | no (5×10⁻⁴–2.5×10⁻³) | **1** |
| Diffusion exponent | 4 | yes (≤ 4.3×10⁻¹⁵) | no (0.030–0.112) | **1** |

**In the snapshot, every physics feature at row p uses r[p−w .. p−1]: its window ends one session before the row.** For comparison, the conventional column `RV22_past` at row p uses r[p−21 .. p] (lag 0; `01_prepare_ml_data.py`).

**Revision 2 was wrong about Hurst.** It stated that `hurst_*` at row p uses r[p−w+1 .. p]. That is the original builder's convention, before the combined pipeline's shift. Revision 2's rule was "σ²ₜ uses feature row t − 1". Applied to the snapshot, that rule would make every physics regressor end at r_{t−2} while GX-RV ends at r_{t−1}: the physics features would be one session staler than the information set allows, and staler than the conventional control. No real-data fit was made under revision 2.

### 3.2 F4 timing convention (confirmed 12 Dec 2026, before any real-data fit)

**Rule: every regressor for σ²ₜ is computed over a window that ends at r_{t−1}, the last return in F_{t−1}.**

| Regressor | Value used for σ²ₜ | Window | Lag relative to the variance date t | Further shift applied by F4 |
|---|---|---|---|---|
| physics (all 3 families) | stored row **t** | r[t−w .. t−1] | 1 | **none** (the stored lag is used as is) |
| GX-RV: ln RV22 | stored `RV22_past` row **t − 1** | r[t−22 .. t−1] | 1 | one row (the stored column is lag 0) |

**At a forecast origin t**, σ²ₜ₊₁ therefore uses physics row t + 1 and RV22 row t. Both windows end at r_t, so both are F_t-measurable.

**No feature is double-lagged.** The pipeline's single shift of Hurst is used as is, never reapplied, and all regressors in all arms share the same information cutoff.

**Last scoring origin.** Position 2989 needs the physics value for session 2990, i.e. a window ending at r_{2989}. The snapshot has no row 2990, so this value is computed from the snapshot's own returns with the project's feature functions. Those functions reproduce every stored value to 4×10⁻¹⁵ (§3.1). No data beyond the snapshot is used.

**Comparison with the ML stream.** At origin t, the ML models used physics row t (ending at r_{t−1}) together with lag-0 conventional features. Under this rule, F4 uses one more session of physics information than the ML models did. This is the information-consistent choice for a variance recursion, but it means that the descriptive comparisons with ML (§7) are not exactly information-matched.

**The alternative, for Researcher 1's decision:** use physics row t − 1 and RV22 row t − 2 for σ²ₜ. This matches the ML stream's physics timing, and every regressor would end at r_{t−2}. The cost: the regressors would be one session staler than the GARCH terms.

### 3.3 Leakage rules

| Risk | Rule |
|---|---|
| Future features | No realised future feature value enters any forecast (§4). |
| Standardisation | zₜ = (x̃ₜ − m)/s, with m and s the mean and standard deviation (ddof = 0) of the aligned raw regressor x̃ₜ over t = P₀+1 .. P_T+5. These are exactly the values that enter the training likelihood. Their windows end at r_{P_T+4} or earlier, all inside the training window. m and s are frozen for the scoring block. |
| Estimation | Training-only M window (P₀ .. P_T+5) per fold, as B4. Parameters are frozen through each scoring block. Filtering uses the observed rₚ and the aligned zₚ, purge sessions included. |
| Feature choice | Fixed in §5 before any F4 fit. No statistic that touches scoring blocks is used. |
| Data scope | The checksummed development snapshot only (ending 2023-03-21). The original test period is never accessed. D0–D6 results are read-only. Dated per-origin output goes only to `results/tables/finance/private/`. |
| Start value | σ²_{P₀} = ω + (α + β)·backcast, the B4 rule (arch convention); no regressor before P₀ is needed. |

## 4. Unknown future features (approved; amendment 2)

For h ≥ 2, E[σ²ₜ₊ₕ | F_t] needs zₜ₊ₕ for h ≥ 2, which is not known at t.

**Exact conditional expectation.** If z followed a stochastic model, the exact multi-step variance would be

  E[σ²ₜ₊ₕ | F_t] = ω · E[exp(δ′zₜ₊ₕ) | F_t] + (α + β) · E[σ²ₜ₊ₕ₋₁ | F_t].

For example, if z were a Gaussian AR(1) with persistence ρ and innovation variance q, then

  E[exp(δ′zₜ₊ₕ) | F_t] = exp(δ′ρ^{h−1}zₜ₊₁ + ½ δ′δ · q(1 − ρ^{2(h−1)})/(1 − ρ²)),

which differs from exp(δ′zₜ₊₁) through both the drift towards the mean and the convexity (Jensen) term.

**Primary: the frozen-feature approximation.** zₜ₊ₕ := zₜ₊₁ for h = 2..5, giving

  σ²ₜ₊ₕ = ω e^{δ′zₜ₊₁} + (α + β) σ²ₜ₊ₕ₋₁.

**This is an approximation, not the exact conditional expectation under any stochastic feature model.** It ignores both the drift and the convexity term. Freezing is chosen because no feature model is estimated (estimating one would add a second model and new choices), and because each feature is a 252-session rolling statistic: four steps ahead change at most 4 of its 252 inputs, so ρ is close to 1 and q is small at this horizon. The size of the approximation is measured, not assumed: on training rows only, F4 reports the distribution of |zₜ₊₅ − zₜ₊₁| and the implied factor |e^{δ̂′(zₜ₊₅ − zₜ₊₁)} − 1|.

**Sensitivity (descriptive): training-mean reversion.** zₜ₊ₕ := 0 for h ≥ 2. Under both policies, h = 1 is identical.

**Not allowed:** realised future features, or a feature model tuned on scoring performance.

## 5. Features (approved; amendments 4 and 5)

The features are **prespecified before any F4 fit, but they are not independent of earlier development findings.** Both researchers had seen the ML-stream physics results and F1 when choosing them. Each physics family is represented by one feature, chosen by the rule below:

| Model | Feature | Rule |
|---|---|---|
| GX-H | `hurst_abs_r_252` | the \|r\| version (the target is a magnitude); the 252 window (more responsive, available earlier) |
| GX-PE | `pe_abs_r_252_m3` | \|r\|, 252, order 3 |
| GX-D | `diff_centered_252` | no \|r\| version exists; centring removes drift; 252 |
| GX-RV (control) | ln `RV22_past` | the conventional realised-volatility regressor of the ML stream's conventional set |

**Permutation-entropy order (corrected, amendment 5).** Order 4 (24 ordinal patterns) is also estimable from 252 observations, about 10 per pattern on average. Its pattern-frequency estimates, however, have greater finite-sample uncertainty than order 3's (6 patterns, about 42 per pattern). Order 3 is chosen for that lower uncertainty, not because order 4 is unavailable.

**F1 disclosure (kept).** In F1, only the entropy of |r| (GX-PE's feature) survived its full-development intervals, and F1's own fold-1 training-only correlation for it was only −0.08. All three families are kept regardless, so F1 neither adds nor removes a family. F1 did influence the researchers' expectations.

**Secondary (descriptive, not tested):** per-fold training-only selection over all 16 physics features by inner-validation QLIKE, using the F3 procedure.

## 6. Matched ablations

All arms share the fold, M window, estimator, bounds, start rule, optimiser starts (§8), filtering, timing rule (§3.2), future-feature policy and evaluation origins. Only the variance regressor differs.

| Arm | Regressor(s) | Role |
|---|---|---|
| B4 | none (δ ≡ 0) | comparator: the archived F2 forecasts |
| GX-H, GX-PE, GX-D | one physics feature | the treatments |
| GX-RV | ln RV22 | conventional control |
| GX-ALL | the three physics features | descriptive joint effect |
| GX-ALL minus one (3 arms) | two physics features | descriptive leave-one-out |

## 7. Inference (amendment 3)

**Primary F4 family: 72 tests, one Holm correction.**
- {GX-H, GX-PE, GX-D} × {vs B4, vs GX-RV} × {squared error, absolute error, QLIKE} × HAC lags {4, 10, 20, 40}.
- The tests use the reused session-aware `dm_test` on the 1,008 scoring origins. R1–R5 apply as in F2/F3.
- The lags are bandwidth checks of 18 hypotheses (decision 1).
- The completed F2/F3 60-test family is **not reopened**.

**Descriptive only:**
- GX-RV vs B4, GX-ALL, and the leave-one-out arms;
- the mean-reversion sensitivity and the secondary mapping;
- block-bootstrap intervals (5,000 replicates, seed 42, blocks 5/20/60);
- per-fold δ̂ with sandwich standard errors and the likelihood-ratio statistic against B4;
- the §5 secondary selection;
- comparisons with Ridge E0 and the MLP.

## 8. Frozen numerical conventions (amendment 7)

| Item | Frozen rule |
|---|---|
| Objective | Mean Gaussian negative log-likelihood over the M window (full constant), using the §2 recursion and the §3.3 start value. No clipping of σ². |
| Optimiser | scipy `minimize`, SLSQP, the §2 bounds and linear constraint, `ftol` = 10⁻¹², `maxiter` = 2,000, numerical gradients (scipy default) |
| Starts, in order | **S1:** the fold's archived B4 estimates (ω, α, β), δ = 0. **S2:** (α, β) = (0.05, 0.90), δ = 0, ω = v(1 − α − β). **S3:** (α, β) = (0.10, 0.80), δ = 0, ω = v(1 − α − β). S2 and S3 are the protocol's retry starts. |
| A start fails if | SLSQP reports failure; or any parameter, σ² or the objective is non-finite; or any training σ² ≤ 0; or the nested-optimum check fails, i.e. the GX log-likelihood is lower than B4's archived log-likelihood by more than 10⁻⁶ (a GX optimum cannot be worse than its restriction δ = 0) |
| Retry and failure | The next start is tried only after a failure. After three failures, the arm is marked failed in that fold, with no substitution; R1/R4 then apply to its tests as in F3. |
| δ at a bound | Flagged when \|δⱼ\| ≥ 3 − 10⁻⁴ (the tolerance of CL-10). This is reported, not a failure. Its sandwich standard error is reported as undefined. |
| α + β at the bound | Flagged when α + β ≥ 1 − 10⁻⁶ |
| Standard errors | Sandwich: a numerical Hessian (central differences, relative step 10⁻⁴) and the outer product of the per-observation scores |
| Secondary mapping | E[√(Σₕ r²ₜ₊ₕ) \| F_t] by Monte Carlo: 10,000 paths, Gaussian innovations, regressor frozen as in §4. One `RandomState(20261211 + 100·fold + model_index)` per fold and arm, with origins drawn in order. model_index continues the protocol's list: GX-H 11, GX-PE 12, GX-D 13, GX-RV 14, GX-ALL 15, then the leave-one-out arms without H, PE and D 16, 17 and 18. |
| Overflow and underflow checks (each must pass, or the arm fails in that fold) | s > 10⁻⁸ for every regressor, i.e. the regressor is not constant. \|δ′zₜ\| < 50 at every training and scoring step, so exp() is nowhere near overflow or underflow. Every σ² finite, with 10⁻¹² < σ² < 10⁸ (percent²). Every forecast path finite and positive. The count of forecasts below the QLIKE floor (10⁻⁶) is reported. The maximum \|zₜ\| in each scoring block is reported, and values above 10 are flagged as extrapolation. |

**Reproduction of B4 (δ = 0).** All four checks are required in every fold.
1. Under the frozen δ ≡ 0, with arch's own GARCH starting value (its grid search) and arch's bounds and constraint, the F4 estimator reproduces the archived B4 parameters to 10⁻⁴ relative and its log-likelihood to 10⁻⁶.
2. At the archived B4 parameters with δ = 0, the F4 recursion reproduces the archived log-likelihood to 10⁻⁸.
3. At the same parameters, it reproduces the archived F2 forecasts to 10⁻¹² relative.
4. At the same parameters, it reproduces the archived F2 secondary mapping exactly, using B4's seed.

## 9. Validation before any real fit (synthetic data only)

- B4 reproduction, as in §8 checks 1–4, on simulated GARCH data.
- δ recovery from a simulated GARCH-X with a persistent bounded feature, over several replications.
- Positivity and finiteness under extreme z, and the overflow guard firing.
- Causality: changing returns or features after t leaves the forecast at t unchanged.
- Standardisation moments come only from the training rows defined in §3.3.
- The timing rule: the aligned regressor for σ²ₜ never uses r_t or later.
- The frozen-feature analytic path equals Monte Carlo under a frozen regressor.
- The exact AR(1) expectation formula in §4 matches simulation (so that the approximation is stated correctly).

**Synthetic validation status (after commit 4e31ed7, before any real-data fit):** implemented in [f4_models.py](../../python/finance/f4_models.py) and [test_f4_synthetic.py](../../python/finance/test_f4_synthetic.py), **28/28 pass** (`results/tables/finance/f4_python_synthetic.json`). The δ = 0 checks give: recursion bit-identical to B4; parameters 7.5×10⁻⁵ relative from arch's optimum (limit 10⁻⁴) and log-likelihood 4.6×10⁻⁷ (limit 10⁻⁶), with the F4 optimum never worse than arch's; forecasts within 3×10⁻¹⁶; secondary mapping and start value identical. δ is recovered (mean 0.492 against 0.5 over 8 replications), and the sandwich standard error is consistent with the replication spread (ratio 1.22). No design value was changed after the tests.

Then, on real data and per fold: an independent Mathematica refit of GX-H, GX-PE, GX-D and GX-RV, with parameters, log-likelihoods and forecasts compared.

## 10. Decision before fitting

**Confirmed:** the §3.2 timing convention, in which every regressor's window ends at r_{t−1} (physics row t; RV22 row t − 1), with no double lag. Confirmed on 12 Dec 2026, after commit 22a5aa4, before any real-data fit.

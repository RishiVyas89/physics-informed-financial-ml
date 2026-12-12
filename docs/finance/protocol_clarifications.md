# Protocol clarification log

Protocol: `python/finance/f_protocol.json`, id `F-econometrics-v0.1-F0-proposed`, kept unchanged. **CL-1 to CL-5 were approved by decision 5 of the PR #1 review and are part of protocol v1.0** (`python/finance/f_protocol_v1.0.json`; decision log `docs/finance/protocol_v1.0_decision_log.md`). CL-6 (EGARCH centring) is recorded there and was **approved by Researcher 1 on 12 Dec 2026 at 17:52 IST (WhatsApp)**, before he had seen any F3 result. CL-7 to CL-10 (below) were acknowledged by Researcher 1 on 12 Dec 2026 at 18:03 IST. CL-11 to CL-17 were acknowledged by Researcher 1 on 12 Dec 2026 at 19:48 IST.

A *clarification* fixes how the code implements a point the protocol states but leaves underspecified. It does not change any model, sample, information set, mapping, loss, test family or decision rule. A change to the protocol would need a new protocol version agreed with Researcher 1 before any scoring.

Every entry here was decided before any model was fitted or scored on the real development folds.

| ID | Protocol location | Clarification | Decided | Implemented in |
|---|---|---|---|---|
| CL-1 | `forecast_mapping.secondary_prespecified`, `simulation_multistep` (seed `20261211 + 100*fold + model_index`) | `model_index` = 1-based position in the protocol's candidate list: B1_HV22 = 1, B2_EWMA94 = 2, B2b_EWMA_ML = 3, B3_ARCH1_N = 4, B4_GARCH11_N = 5, A1_GARCH11_t = 6, A2_GJR111_N = 7, A3_GJR111_t = 8, A4_EGARCH111_N = 9, A5_EGARCH111_t = 10 (A5 is now EGARCH-GED, index unchanged; see D-A5) | accepted by Researcher 2, 2026-12-12 | `f2_models.MODEL_INDEX` |
| CL-2 | `estimation.starting_values` (retry from (α, β) = (0.05, 0.90), then (0.10, 0.80)) | ARCH(1) has no β, so its retry starts are α = 0.05, then α = 0.10, with ω = mean(x²)·(1 − α) by variance targeting. The GARCH(1,1) starts are exactly as written, with ω = mean(x²)·(1 − α − β). The three-failure rule and no-substitution rule are unchanged | accepted, 2026-12-12 | `f2_models.RETRY_STARTS`, `_arch_fit` |
| CL-3 | `forecast_mapping.secondary_prespecified` | B1_HV22 is a scaled realised-volatility rule with no stochastic model, so the secondary (Monte Carlo) mapping is undefined for it and is reported as NaN/null. Its primary forecast is unaffected | accepted, 2026-12-12 | `f2_models.forecast` |
| CL-4 | `candidate_models.F2_conventional` B2b (λ ∈ [0.80, 0.995]) | λ is found by a bounded scalar search. Because that search stops just inside a bound, the likelihood is also evaluated at both bounds, and an endpoint is taken when it is higher. A λ on a bound is reported (`lambda_at_bound`), not substituted or re-tuned | accepted, 2026-12-12 | `f2_models.fit_model` |
| CL-5 | `folds.reuse_not_reimplement` | The primary fold geometry comes from the audited `python/evaluate_xgboost_physics.folds`, imported unmodified (`f2_models.audited_fold_plan`). The independent re-implementation `f2_models.fold_plan` is kept as a cross-check that must agree exactly in every key of every fold; `checked_fold_plan` stops with an error otherwise. To allow the import, scikit-learn 1.9.1 (with cloudpickle 3.1.2, joblib 1.6.0, threadpoolctl 3.7.0) and xgboost 3.4.1 were installed into `.venv-finance` at the `requirements.txt` pins and added to `requirements-finance.txt`. xgboost is needed only because the audited module imports it at module level; F2 never calls it | accepted, 2026-12-12 (both installs approved) | `f2_models.audited_fold_plan`, `checked_fold_plan`; `requirements-finance.txt` |

**Verification.** The synthetic tests (`python/finance/test_f2_synthetic.py`, 25/25) check:
- the audited plan reproduces the F0-verified positions (estimation ends 1976/2228/2485/2737, 4 × 252 scoring origins);
- the independent plan agrees with it exactly;
- a one-session shift in a single fold is detected;
- the two still agree on a different gap layout.

The F0 regression tests (23/23) and the F2 Mathematica cross-check (21/21) still pass with the new environment.

## F3 implementation conventions (recorded 2026-12-12, before any real-data F3 fit; acknowledged by Researcher 1 on 12 Dec 2026 at 18:03 IST)

**Acknowledged by Researcher 1 on 12 Dec 2026 at 18:03 IST**, as implementation clarifications, in his review of commit f4d44b0. Two separate events: (1) pre-fit documentation: Researcher 2 wrote CL-7 to CL-10 into this file before the real-data F3 run, and they were first committed together with the F3 results in f4d44b0 (17:52:48 IST); (2) later review: Researcher 1 acknowledged them after he had seen those results. The conventions themselves are unchanged.

Protocol v1.0 leaves these details open. Each is fixed here before fitting, verified on synthetic data in `test_f3_synthetic.py` (60/60), and applied identically to every fold and window.

| ID | Protocol field | Convention | Implemented in |
|---|---|---|---|
| CL-7 | `estimation.starting_values` (A models) | The retry starts (α, β) = (0.05, 0.90), then (0.10, 0.80) are extended as follows: γ = 0 for GJR and EGARCH; ν at arch's own default start (Student-t: kurtosis based; GED: 1.5); ω by variance targeting, ω = mean(x²)(1 − α − β). For EGARCH, ω is set by log-variance targeting, ω = (1 − β) ln mean(x²). A start also fails if it returns non-finite parameters or a non-finite likelihood | `f3_models._retry_start`, `fit_model` |
| CL-8 | `simulation_multistep`, `secondary_prespecified` (seed per fold and model) | For the inner-validation forecasts, a fresh RandomState with the same seed (20261211 + 100·fold + model_index) is used, so validation and scoring draws are each reproducible. Validation origins are never scored, so reusing the stream does not link the two | `run_f3.py` |
| CL-9 | `information_sets.state_initialisation` ("EGARCH: arch log analogue") | EGARCH starts at ln σ²₀ = ω_arch + β ln(backcast), i.e. arch's EGARCH recursion with no shock terms at t = 0. Our own recursion equals arch's conditional variance to 8×10⁻¹⁶ (synthetic) and is checked again in every real fold | `f3_models.start_value` |
| CL-10 | R5 (bounds) and the selection tie-break | ν counts as "at a bound" when it is within 10⁻⁴ of 1.05 or 500 (GED) or of 2.05 or 500 (t). A selection tie means exactly equal inner-validation QLIKE in floating point; it is broken by fewer parameters, then the lower ID | `f3_models.fit_model`, `select` |

## F5 implementation conventions (recorded 2026-12-12, before any real-data VaR/ES scoring; acknowledged by Researcher 1 on 12 Dec 2026 at 19:48 IST)

Researcher 1's review of 12 Dec 2026, 18:03 IST (of commit f4d44b0) asked F5 to proceed under the existing risk protocol, with all remaining VaR/ES choices documented and frozen before scoring. CL-11 to CL-17 were written here before the real-data scoring run, and F5 was then scored and committed (9e023f4, 18:14 IST) without any change to them. Researcher 1 had not reviewed CL-11 to CL-17 themselves at that point.

**Acknowledged and approved by Researcher 1 on 12 Dec 2026 at 19:48 IST**, as implementation conventions, in his review of commit 123a0e8. Two separate events: (1) pre-scoring documentation by Researcher 2, before the real-data F5 run (committed with the results in 9e023f4, 18:14 IST); (2) later review by Researcher 1, after he had seen the F5 results. The conventions and results are unchanged.

Protocol v1.0 (`risk_F5_outline`) leaves these details open. Each was fixed before any real-data VaR/ES was computed and is verified in `test_f5_synthetic.py` (42/42).

| ID | Protocol field | Convention | Implemented in |
|---|---|---|---|
| CL-11 | `models` (historical simulation, trailing 500) | The window is the 500 losses −r[t−499 .. t], ending at the origin; it may cross fold and purge boundaries, because those are past returns. VaR = the k-th largest loss and ES = the mean of the k largest, with k = ⌈500(1 − a)⌉ (25 at 95%, 5 at 99%) | `f5_risk.hs_var_es` |
| CL-12 | `models` (parametric) | Zero conditional mean, one-step σ_{t+1|t} from the same training-only M-window fits as F2/F3 (refitted and checked to equal the committed parameters), and the model's own unit-variance law: EWMA94 and B4 Gaussian; A1 Student-t with the fitted ν; "F3 selected" takes the selected candidate's law in each fold (from `f3_results.json`: A5 GED, A3 t, A1 t, A4 Gaussian). One-day EGARCH variance is deterministic, so no simulation is needed. VaR = σq_a and ES = σE[z | z > q_a]; GED quantiles and ES are computed numerically | `f5_risk.quantile_es`, `run_f5.py` |
| CL-13 | `VaR_tests` (Christoffersen) | A transition is counted only when t and t+1 are both scoring origins in the same fold and their session positions differ by 1, so fold boundaries and the purge gap break the chain. LR_cc = LR_pof + LR_ind, with both computed on the transition sample. "Not defined" when no exceedance (or no non-exceedance) has an eligible successor. 0 log 0 = 0. **Asymptotic p-values are primary, as specified.** Monte Carlo p-values (Dufour 2006; 10,000 simulations with the same positions and folds) are reported alongside them, because the synthetic check found that the asymptotic LR_ind rejects i.i.d. hits 9.5% of the time at 95% (1.9% at 99%) | `f5_risk.christoffersen`, `christoffersen_mc` |
| CL-14 | `VaR_tests` (pinball), `ES_tests` (FZ0) | Pinball loss for the level-a quantile of the loss: (a − 1{L ≤ VaR})(L − VaR). FZ0 on returns Y = −L with v = −VaR, e = −ES and tail probability 1 − a. Both are reported as means, pooled and by fold. As descriptive comparisons only, each model is compared with B4 using the reused session-aware HAC DM test (lags 4, 10, 20, 40), unadjusted | `f5_risk.pinball`, `fz0`; `run_f5.py` |
| CL-15 | `ES_tests` (McNeil–Frey) | The exceedance residuals are (L − ES)/σ for the parametric models and (L − ES) for historical simulation. The test is one-sided (H1: mean > 0, i.e. ES too low), using the Efron–Tibshirani bootstrap of the t statistic on mean-centred residuals with 10,000 replicates. "Not defined" with fewer than two exceedances | `f5_risk.mcneil_frey` |
| CL-16 | `ES_tests` (Acerbi–Szekely Z2, secondary) | 10,000 scenarios. Each scenario draws all origins' losses independently from that origin's predictive law (historical simulation: uniform draws from its 500-loss window). One-sided p = (1 + #{Z2_sim ≥ Z2_obs})/(1 + 10,000) | `f5_risk.z2_test` |
| CL-17 | seeds; origins; multiplicity | Seeds: RandomState(base + 10·m + ℓ), where m = 1..5 for HS, EWMA94, B4, A1 and F3 selected, ℓ = 0 for 95% and 1 for 99%, and base = 20261216 (McNeil–Frey), 20261316 (Z2) or 20261416 (Christoffersen Monte Carlo). Origins: the 1,008 scoring origins except position 2989 (2023-03-21), whose r_{t+1} is outside the snapshot, giving 1,007 (252/252/252/251 by fold). **The F5 backtests are model-adequacy diagnostics: they are not part of the closed 60-test family, are reported unadjusted, and are not confirmatory** | `run_f5.py` |

## Approved decisions (now in protocol v1.0)

| ID | Decided | Decision | Basis | Status |
|---|---|---|---|---|
| D-A5 | 2026-12-12, Researcher 2 (option A of [egarch_t_moments.md](egarch_t_moments.md)) | Candidate A5_EGARCH111_t is replaced by **A5_EGARCH111_GED**: EGARCH(1,1,1) with unit-variance generalised-error innovations of shape ν, ν > 1. Index 10 and the selection rule are unchanged. Multi-step forecasts use the project's seeded simulator (`egarch_sim.py`); arch with a seeded `rng` callable is the cross-check | Under Student-t innovations, E[σ^p_{t+h}] is infinite for h ≥ 2 (both forecast mappings undefined). Under the GED with ν > 1, all moments are finite | **entered in protocol v1.0** (2026-12-12) with ν ∈ [1.05, 500]; a fitted ν at the bound is flagged. **Approved by Researcher 1** (WhatsApp message sent on 12 Dec 2026 at 17:52 IST). Researcher 2 states that this was before Researcher 1 had seen any F3 result; the F3 results commit f4d44b0 was created at 17:52:48 IST and pushed after that |

**Verification (synthetic, `test_oi1_egarch.py`, 10/10).** GED draws have unit variance and the correct E|z|. The seeded simulator equals arch's simulation with the same draws (2×10⁻¹⁶). Monte Carlo converges to the exact moments (by quadrature) at ν = 1.05, 1.4 and 2, with |z| ≤ 1.9 at 10⁴–10⁶ paths, and GED with ν = 2 reproduces the Gaussian exactly.

## Open items (found, not resolved; not clarifications)

| ID | Found | Issue | Affects | Proposed handling (for the protocol review) |
|---|---|---|---|---|
| OI-1 (resolved in code 2026-12-12: `egarch_sim.py` primary, arch + seeded `rng` cross-check) | 2026-12-12, rerunning the F0 tests | In arch 9.0.0, `forecast(method="simulation", random_state=RandomState(seed))` is **not reproducible**: repeated calls with the same seed give different sums (e.g. 7.554, 7.517, 7.597 at 1,000 paths). The `random_state` argument seeds only the *bootstrap* method; the *simulation* method draws from the distribution's own unseeded generator. So the protocol's `simulation_multistep` wording ("numpy RandomState(seed …)") does not in fact fix the EGARCH draws | F3 (A4/A5 EGARCH multi-step forecasts). Not F2: the F2 secondary mapping uses the project's own seeded Monte Carlo, which the tests show to be reproducible | Before F3, either pass a seeded `rng` callable to `forecast` or use the project's own seeded EGARCH simulator (already verified against arch in F0, `egarch_simulation_forecast_convergence`). Add a reproducibility test. This needs agreement because it changes how, not whether, the seed is applied |

The F0 result `f0_python_synthetic.json` (committed in F0) was left as committed. Its EGARCH simulation sums vary from run to run for the reason above, but its check passes on every run.

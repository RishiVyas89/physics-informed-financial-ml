# Protocol clarification log

Protocol: `python/finance/f_protocol.json`, id `F-econometrics-v0.1-F0-proposed`, kept unchanged. **CL-1 to CL-5 were approved by decision 5 of the PR #1 review and are part of protocol v1.0** (`python/finance/f_protocol_v1.0.json`; decision log `docs/finance/protocol_v1.0_decision_log.md`). CL-6 (EGARCH centring) is recorded there.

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

## Approved decisions (now in protocol v1.0)

| ID | Decided | Decision | Basis | Status |
|---|---|---|---|---|
| D-A5 | 2026-12-12, Researcher 2 (option A of [egarch_t_moments.md](egarch_t_moments.md)) | Candidate A5_EGARCH111_t is replaced by **A5_EGARCH111_GED**: EGARCH(1,1,1) with unit-variance generalised-error innovations of shape ν, ν > 1. Index 10 and the selection rule are unchanged. Multi-step forecasts use the project's seeded simulator (`egarch_sim.py`); arch with a seeded `rng` callable is the cross-check | Under Student-t innovations, E[σ^p_{t+h}] is infinite for h ≥ 2 (both forecast mappings undefined). Under the GED with ν > 1, all moments are finite | **entered in protocol v1.0** (2026-12-12) with ν ∈ [1.05, 500]; a fitted ν at the bound is flagged |

**Verification (synthetic, `test_oi1_egarch.py`, 10/10).** GED draws have unit variance and the correct E|z|. The seeded simulator equals arch's simulation with the same draws (2×10⁻¹⁶). Monte Carlo converges to the exact moments (by quadrature) at ν = 1.05, 1.4 and 2, with |z| ≤ 1.9 at 10⁴–10⁶ paths, and GED with ν = 2 reproduces the Gaussian exactly.

## Open items (found, not resolved; not clarifications)

| ID | Found | Issue | Affects | Proposed handling (for the protocol review) |
|---|---|---|---|---|
| OI-1 (resolved in code 2026-12-12: `egarch_sim.py` primary, arch + seeded `rng` cross-check) | 2026-12-12, rerunning the F0 tests | In arch 9.0.0, `forecast(method="simulation", random_state=RandomState(seed))` is **not reproducible**: repeated calls with the same seed give different sums (e.g. 7.554, 7.517, 7.597 at 1,000 paths). The `random_state` argument seeds only the *bootstrap* method; the *simulation* method draws from the distribution's own unseeded generator. So the protocol's `simulation_multistep` wording ("numpy RandomState(seed …)") does not in fact fix the EGARCH draws | F3 (A4/A5 EGARCH multi-step forecasts). Not F2: the F2 secondary mapping uses the project's own seeded Monte Carlo, which the tests show to be reproducible | Before F3, either pass a seeded `rng` callable to `forecast` or use the project's own seeded EGARCH simulator (already verified against arch in F0, `egarch_simulation_forecast_convergence`). Add a reproducibility test. This needs agreement because it changes how, not whether, the seed is applied |

The F0 result `f0_python_synthetic.json` (committed in F0) was left as committed. Its EGARCH simulation sums vary from run to run for the reason above, but its check passes on every run.

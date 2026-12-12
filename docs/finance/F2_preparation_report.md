# F2 preparation: conventional volatility models, synthetic validation

Researcher 2, finance stream. Prepared 2026-12-12 on `research/financial-econometrics`.

**Scope.** This milestone implements the F2 models and validates them on simulated data only. **No model was fitted or scored on the real development folds**, and no market data was read. [f_protocol.json](../../python/finance/f_protocol.json) is unchanged, and its review with Researcher 1 is still pending.

## 1. What was implemented

[f2_models.py](../../python/finance/f2_models.py) implements the five F2 candidates exactly as the protocol specifies:

| ID | Model | Estimated | Multi-step variance |
|---|---|---|---|
| B1_HV22 | RV5_hat = sqrt(5/22) · RV22_past, where RV22_past = sqrt(Σ of the last 22 r²) as in `01_prepare_ml_data.py` | nothing | flat |
| B2_EWMA94 | σ²_t = 0.94 σ²_{t−1} + 0.06 ε²_{t−1} | nothing | flat |
| B2b_EWMA_ML (secondary) | as B2, with λ by Gaussian QMLE on the training-only M window, λ ∈ [0.80, 0.995] | λ | flat |
| B3_ARCH1_N | σ²_t = ω + α ε²_{t−1}, Gaussian QMLE (arch 9.0.0) | ω, α | ω + α · previous |
| B4_GARCH11_N | σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}, Gaussian QMLE (arch 9.0.0) | ω, α, β | ω + (α+β) · previous |

The protocol rules the code enforces:

- **Units.** Estimation is on 100·r. Variance forecasts are divided by 10⁴ before use, so RV5 is in decimal units. Nothing is annualised.
- **Estimation window M.** Positions P₀ … P_T + 5, with parameters estimated once per fold. A missing return in the window aborts the fit; nothing is bridged.
- **Start value** (arch convention). σ²₀ = ω + (α + β)·backcast, where the backcast is the 0.94-weighted mean of the first 75 squared returns in the window. For EWMA this gives σ²₀ = backcast, which is also what arch's own EWMA does.
- **Scoring blocks** (causal state updates). With frozen parameters, the recursion runs from the window start through every session up to the origin, including the purge-gap sessions 2429–2433 and sessions outside the matched sample. This is filtering, not refitting.
- **Origins.** Forecast origins inside the estimation window are refused.
- **Primary mapping.** RV5_hat(t) = sqrt(Σ_{h=1..5} E[σ²_{t+h} | F_t]).
- **Secondary mapping.** E[sqrt(Σ r²_{t+h}) | F_t] by Monte Carlo: 10,000 paths, `RandomState(20261211 + 100·fold + model_index)`. Reported separately and not part of the primary test family.
- **Starting values and failures.** arch's default first; on `convergence_flag ≠ 0`, retry from (α, β) = (0.05, 0.90), then (0.10, 0.80), with ω by variance targeting. After three failed starts the model is marked failed for that fold, its forecast is refused, and nothing is substituted.
- **Diagnostics** (training window only): log-likelihood, AIC, BIC, persistence, half-life, unconditional variance, robust standard errors, Ljung–Box on z and z² at lags 5/10/22, and ARCH-LM on z at 5 lags.

## 2. Implementation choices the protocol leaves open (accepted as clarifications)

These are written into the code and its docstring. None of them changes `f_protocol.json`. They were accepted by Researcher 2 and will be presented alongside the protocol in the review with Researcher 1.

1. **`model_index` for the Monte Carlo seed.** The protocol names it but doesn't define it. I used the 1-based position in the protocol's candidate list: B1 = 1, B2 = 2, B2b = 3, B3 = 4, B4 = 5, then A1–A5 = 6–10.
2. **ARCH(1) retry starts.** The protocol's retries are (α, β) pairs, but ARCH(1) has no β. I used α = 0.05, then 0.10, with ω = mean(x²)·(1 − α).
3. **B1 secondary mapping.** HV22 has no stochastic model, so the Monte Carlo mapping is undefined for it and is recorded as NaN.
4. **B2b at a bound.** The bounded search (Brent) stops just inside a bound. The code also evaluates the likelihood at both bounds, takes an endpoint when it is better, and flags `lambda_at_bound`.
5. **Fold geometry.** The primary path now imports the audited `evaluate_xgboost_physics.folds` unmodified (`audited_fold_plan`). The re-implementation `fold_plan` is kept as an independent cross-check that must agree exactly (`checked_fold_plan`). scikit-learn 1.9.1 and xgboost 3.4.1 (the latter is imported at module level by the audited code) were installed into `.venv-finance` at the `requirements.txt` pins.

All five were accepted on 2026-12-12 and are recorded as clarifications, not changes, in [protocol_clarifications.md](protocol_clarifications.md). That log also records open item **OI-1**: in arch 9.0.0, `random_state` does not seed simulation forecasts, which affects F3 EGARCH but not F2.

## 3. Synthetic validation: Python ([test_f2_synthetic.py](../../python/finance/test_f2_synthetic.py)), 25/25 pass

**Test data.** A synthetic GARCH(1,1) series (percent scale: ω = 0.02, α = 0.08, β = 0.90; seed 20261211) has the same length as the development snapshot (2,990 sessions). It is placed on the fold layout verified in F0, which uses only integers: first matched origin 483, purge rows 2429–2433, and 2,502 matched rows. All five models are fitted in all four outer folds. Runtime is about 30 s.

| Check | Result |
|---|---|
| Fold plan | Estimation ends 1976/2228/2485/2737, inner ends 1719/1971/2223/2480, 4 × 252 scoring origins, train sizes 1489–2245 and inner sizes 1232–1988 all reproduce F0, from the audited `folds()`; the independent `fold_plan` agrees exactly and a one-session shift is detected |
| Recurrence | own recursion vs arch with fixed parameters: variance within 7×10⁻¹⁶ relative, log-likelihood within 2×10⁻¹³, for EWMA94, EWMA-ML, ARCH(1) and GARCH(1,1) |
| Positivity | all filtered and forecast variances > 0 in every fold and model, including a series with an injected −20% day |
| Recovery, GARCH | 200 replicates each at the first and last fold sizes (n = 1,494 and 2,255): the true values lie inside the 5–95% range of the estimates, with no convergence failures. Median persistence ≈ 0.978 against 0.98 true. Spread at fold size is wide (β from 0.87 to 0.93) |
| Recovery, ARCH(1) | n = 1,494, 200 replicates, true (0.5, 0.4): median (0.501, 0.397), true values covered |
| Recovery, EWMA λ | n = 2,000, 100 replicates, true 0.94: median 0.941, 5–95% range [0.928, 0.954] |
| EWMA-ML | own bounded QMLE equals arch's EWMA estimate (0.934119); a series whose optimum is at 0.995 returns exactly 0.995, flagged |
| Per-origin forecasts | at sampled origins in every fold, including the first origins after the purge gap, the 5-step variance path equals arch's own forecast with frozen parameters on r[P₀..t] to within 4.5×10⁻¹⁶ relative |
| Multi-step | analytic Σ E[σ²] = 3.4358 vs Monte Carlo 3.4355 (s.e. 0.0040, 400k paths); EWMA forecast exactly flat |
| Secondary mapping | reproducible for a fixed seed, changes with the fold seed, and lies below the primary mapping at every origin (Jensen gap 5.4–6.0%) |
| Convergence | ARCH and GARCH forecasts converge to ω/(1−persistence), with relative error < 3×10⁻¹⁵ at h = 5,000 |
| Shock response | a 3% shock on the origin day changes the h = 1 variance by exactly α·Δε², then decays by exactly (α+β) per step (GARCH 0.951, ARCH 0.110); for EWMA the shock persists (ratio 1) |
| No look-ahead, parameters | altering every return after P_T + 5 leaves every fitted parameter and start value unchanged, in every fold and model |
| No look-ahead, forecasts | at several origins per model, replacing all later returns, or truncating the series at t, leaves the forecast at t bit-identical. Changing r_t does move it |
| Batch = sequential | forecasting all 252 fold-2 origins in one pass equals forecasting each origin from a series truncated at t |
| Purge gap | altering a gap-session return leaves the 200 earlier fold-2 forecasts unchanged and changes all 52 later ones, so gap sessions are filtered, not skipped |
| Abort rules | a missing return in the window or in the state path raises an error; origins inside the window are refused |
| Units | the decimal recursion with ω/10⁴ equals variance/10⁴ (to 10⁻¹²); log-likelihood shifts by exactly n·ln 100; λ does not depend on the scale; median synthetic RV5 is 0.018 in decimal units |
| HV22 | equals sqrt(5/22) × the pandas rolling definition |
| Retry and failure rule | with forced non-convergence, the code tries the default start, then (0.05, 0.90), then (0.10, 0.80), with ω targeted. It succeeds on the second start when allowed; after three failures it marks the model failed and refuses to forecast |

## 4. Mathematica implementation and cross-check

[F2_conventional_models.wl](../../mathematica/finance/F2_conventional_models.wl), run on the Mathematica 13.0.1 kernel, independently implements:
- the compiled variance recursion and arch-style backcast;
- the Gaussian log-likelihood with constants;
- GARCH(1,1) and ARCH(1) estimation by `FindMinimum` (interior point) under the same constraints;
- EWMA-λ by a bounded search with the same endpoint rule;
- frozen-parameter filtering through all sessions, analytic multi-step paths, the RV5 mapping and HV22.

**Mathematica's own checks: 8/8 pass.**
- variance positivity in every fold and model
- multi-step sum against its own Monte Carlo
- convergence to the unconditional variance
- shock impact and decay
- no look-ahead, for both forecasts and parameters
- percent/decimal conversion
- comparison with the built-in `EstimatedProcess[…, GARCHProcess[1,1]]`: within 0.4%, given its different start-value convention

**Cross-check with Python ([compare_f2.py](../../python/finance/compare_f2.py)): 21/21 agree.** Each layer isolates a different part of the code:

| Layer | What it isolates | Worst gap |
|---|---|---|
| Mathematica log-likelihood at arch's parameters | likelihood code | 9×10⁻¹³ absolute |
| Mathematica RV5 forecasts with arch's parameters, all 4 × 252 origins × 5 models | filtering, multi-step, mapping, units, HV22 | 8.9×10⁻¹⁵ relative |
| Independent estimates: parameters | optimisers | 2.2×10⁻⁴ relative (ARCH), 1.6×10⁻⁴ (GARCH), 8×10⁻⁹ (λ) |
| Independent estimates: maximised log-likelihood | optimum reached | ≤ 4.2×10⁻⁷; Mathematica is never lower than arch |
| Independent estimates: forecasts | end-to-end | 2.8×10⁻⁵ relative |

Both optimisers find the same optimum. Mathematica's log-likelihood is marginally higher by at most 4×10⁻⁷, so arch stops very slightly short, which is far below anything that would matter for forecasts.

## 5. Not done in this milestone

- No fitting, filtering or scoring on the real development folds. No real-data runner has been written yet.
- No QLIKE, RMSE or MAE, and no DM tests. Those belong to F2 execution once the protocol is approved.
- The F3 models (GARCH-t, GJR, EGARCH) and the risk and regime analyses are not part of this milestone.

## 6. Reproduce

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f2_synthetic.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F2_conventional_models.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f2.py
```

Outputs, all synthetic, in `results/tables/finance/`:
- `f2_python_synthetic.json`
- `f2_synthetic_series.csv`
- `f2_python_synthetic_forecasts.csv`
- `f2_mathematica_synthetic.json`
- `f2_crosscheck.json`

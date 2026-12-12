# Protocol v1.0: decision log

**Protocol:** [`python/finance/f_protocol_v1.0.json`](../../python/finance/f_protocol_v1.0.json) (`F-econometrics-v1.0`). It supersedes v0.1, [`f_protocol.json`](../../python/finance/f_protocol.json), which is kept unchanged as the record of the proposal. v1.0 stores v0.1's SHA-256.

**Review:** Researcher 1 (Pranay) reviewed PR #1, and Researcher 2 approved all of his decisions on 2026-12-12.

**Timing:** every decision below was made **before any model was fitted or scored on the real development folds**. F1 was descriptive only, and F0/F2-preparation used synthetic data only.

## Decisions on PR #1

| # | Decision (Researcher 1, approved) | How v1.0 implements it |
|---|---|---|
| 1 | Keep all 60 tests in one primary Holm-corrected family. Clearly distinguish bandwidth sensitivity checks from independent comparisons | `evaluation.family_size` keeps 5 comparisons × 3 losses × 4 HAC lags = 60 tests and one Holm correction. `evaluation.bandwidth_sensitivity` states that the four lags (4, 10, 20, 40) test the *same* comparison–loss hypothesis, so there are 15 distinct hypotheses. All 60 enter Holm, which is conservative. Results are grouped by comparison–loss, and agreement across lags is never counted as replication. `holm_timing`: Holm is applied once, when all 60 p-values exist (after F3). F2 reports C1 and C2 unadjusted |
| 2 | M (matched estimation window) primary, L (longer history) secondary. Clarify that M is a matched-history convention, not an identical information set to the ML models | `information_sets.M_versus_ML_information_set`: M uses exactly the returns contained in the ML training origins' RV5 labels, but the ML models' rolling features (252/504-session Hurst, entropy and diffusion windows, RV22) also use returns before P₀. So the econometric models see slightly *less* history than the ML models. L (all returns from position 1) bounds the effect. L results are descriptive and never enter the test family |
| 3 | Primary mapping sqrt(E[five-session cumulative variance]). Expected realised volatility by simulation as the prespecified secondary mapping. Explain the Jensen gap and its implications for RMSE, MAE and QLIKE | `forecast_mapping.jensen_gap_and_losses` (see below) |
| 4 | Advanced-model selection by inner-validation QLIKE only, with the deterministic tie-break. Freeze the handling of failed candidates and incomplete-fold comparisons before scoring | `model_selection.failed_candidates_and_incomplete_folds`, rules R1–R6 (see below) |
| 5 | Approve CL-1 to CL-5 | `clarifications` (see below) |
| 6 | OI-1: own seeded EGARCH simulator as primary, arch with an explicitly seeded `rng` callable as cross-check; verify reproducibility, innovation conventions and Monte Carlo convergence (Gaussian and Student-t); check that the multi-step expected variance of EGARCH-t is finite | Done; see the note to Researcher 1 below |
| 7 | Python 3.13.3 and Mathematica 13.0.1 acceptable with documented environments | `environment.approved`; `requirements-finance.txt` |

### Note to Researcher 1 on decision 6 (OI-1 and A5)

The investigation you asked for found that **the multi-step expected variance of EGARCH-t is not finite**. So **A5_EGARCH111_t has been replaced by A5_EGARCH111_GED** (decision D-A5, approved by Researcher 2 on 2026-12-12, before any F3 fit, and **approved by Researcher 1 on 12 Dec 2026 at 17:52 IST (WhatsApp), before he had seen any F3 result**; see "Researcher 1 approvals" below).

- **The result.** Under Student-t innovations, E[σ^p_{t+h} | F_t] = ∞ for every p > 0 and h ≥ 2, unless α ≤ −|γ|. The cause is that the Student-t has no moment generating function, and the h = 2 term contains E[exp(α|z| + γz)]. So both the primary and the secondary mapping are infinite for EGARCH-t.
- **Why simulation hides it.** In a synthetic example (α = 0.15, γ = −0.08, ν = 6), the integral diverges only beyond |z| ≈ 100, which simulation essentially never reaches. The simulated mean therefore *looks* converged (5.957 at 10⁶ paths, stable across seeds) while the target is infinite. Derivation and numbers: [egarch_t_moments.md](egarch_t_moments.md).
- **The replacement.** A5 is now EGARCH with unit-variance GED innovations (as in Nelson 1991), shape **ν ∈ [1.05, 500]**. All moments are finite for ν > 1. A fitted ν at the bound is flagged in the results, not substituted. Index 10 and the selection rule are unchanged.
- **The simulator** ([egarch_sim.py](../../python/finance/egarch_sim.py)) is verified in [test_oi1_egarch.py](../../python/finance/test_oi1_egarch.py), 10/10:
  - innovation conventions: unit variance, and E|z| checked by quadrature for the normal, t and GED laws;
  - seeded reproducibility;
  - bitwise agreement with arch when arch is fed the same seeded draws, for normal, t and GED;
  - Gaussian Monte Carlo matching the exact closed-form moments;
  - GED Monte Carlo matching exact quadrature moments at ν = 1.05, 1.4 and 2;
  - the mean of E[ln σ²] matching theory for all three laws.
- **arch's own seeding.** arch's `random_state` argument does not seed `method="simulation"`; the same seed gave 4.332, 4.349 and 4.323. It is never used.

## Jensen gap and the three losses (decision 3)

Let S = Σ_{h=1..5} r²_{t+h}. The target is RV5 = √S.

- **The gap.** The primary forecast is √E[S|F_t] and the secondary is E[√S|F_t]. By Jensen's inequality, √E[S] ≥ E[√S]. On synthetic GARCH(1,1) the gap is about 5–6% (F0 and F2 preparation).
- **QLIKE.** It is evaluated on squares (target² = S, forecast²), and its expected value is minimised by forecast² = E[S|F_t]: **the primary mapping is the QLIKE-consistent forecast.** QLIKE is robust to noise in an unbiased variance proxy (Patton 2011). The secondary mapping understates E[S] and is penalised.
- **RMSE.** On RV5, RMSE is minimised by E[√S|F_t], i.e. the secondary mapping. The primary mapping carries an upward bias of about the size of the gap and pays a squared-bias penalty. The ML models are trained by squared error and so target E[√S|F_t]. RMSE comparisons against them therefore partly reflect the mapping, not only forecasting skill.
- **MAE.** It is minimised by the conditional median of √S, which lies below both mappings for right-skewed S. Neither mapping is MAE-optimal.
- **Consequence.** Each loss is read against the quantity the forecast estimates. QLIKE is the loss consistent with the primary mapping, and the mapping is not switched after scoring. The secondary mapping is reported alongside, so readers can see how much of an RMSE/MAE gap is due to the mapping.

## Frozen rules for failed candidates and incomplete folds (decision 4)

- **R1 (failure).** A model fails in a fold when all three starts fail, or when any of its primary-mapping forecasts in that fold is non-finite or non-positive. It then has no forecasts in that fold: no substitution, no refit with other settings, no partial fold.
- **R2 (selection eligibility).** A candidate whose inner-window fit fails is ineligible for selection in that fold. If all five A candidates fail in the inner window, "F3 selected" is undefined in that fold.
- **R3 (no fallback).** If the selected candidate then fails its outer-window fit, "F3 selected" has no forecasts in that fold. The next-ranked candidate is not used.
- **R4 (incomplete comparisons).** A comparison uses only folds where both models have all 252 forecasts.
  - With fewer than 4 such folds, it is reported as "incomplete (k/4 folds)" and tested on those folds only.
  - With 0 folds, or a degenerate HAC variance, the test is "not estimable" and enters Holm with p = 1. The family stays at 60 tests.
- **R5 (bounds).** A fitted ν or λ at a bound is flagged. It does not make the model fail.
- **R6.** R1–R5 are frozen before any real-data fit.

## Clarifications (decision 5)

These are approved as clarifications, not changes. Details and verification are in [protocol_clarifications.md](protocol_clarifications.md).

- **CL-1:** `model_index` = 1-based position in the candidate list (B1 = 1 … A5 = 10).
- **CL-2:** ARCH(1) retry starts are α = 0.05, then 0.10, with ω = mean(x²)(1 − α).
- **CL-3:** the secondary mapping is undefined for B1_HV22.
- **CL-4:** B2b uses a bounded search plus an explicit evaluation of both bounds; a λ at a bound is flagged.
- **CL-5:** folds come from the audited `evaluate_xgboost_physics.folds` (primary). The independent `fold_plan` must agree exactly. scikit-learn 1.9.1 and xgboost 3.4.1 are pinned in `.venv-finance`.
- **CL-6 (implementation note; approved by Researcher 1 by WhatsApp, 12 Dec 2026, 17:52 IST):** EGARCH centres |z| with E|z| under the innovation law, as v0.1 says. arch always uses √(2/π), so estimates are mapped with ω = ω_arch − α(√(2/π) − E|z|) and reported in the protocol centring. It is the same model and likelihood under a different parameterisation.

## Researcher 1 approvals after v1.0

| Item | Status | Timing |
|---|---|---|
| CL-6 (EGARCH centring and arch reparameterisation) | **approved by Researcher 1** | Researcher 1 (Pranay) approved this in a WhatsApp message sent on 12 Dec 2026 at 17:52 IST. Researcher 2 states that the approval was given before Researcher 1 had seen any F3 result. This is consistent with the repository record: the F3 results commit (f4d44b0) was created at 17:52:48 IST on 12 Dec 2026 and pushed after that. |
| D-A5 (A5 = EGARCH-GED, ν ∈ [1.05, 500], flagged at bound) | **approved by Researcher 1**; it was already approved by Researcher 2 before any F3 fit | Researcher 1 (Pranay) approved this in a WhatsApp message sent on 12 Dec 2026 at 17:52 IST. Researcher 2 states that the approval was given before Researcher 1 had seen any F3 result. This is consistent with the repository record: the F3 results commit (f4d44b0) was created at 17:52:48 IST on 12 Dec 2026 and pushed after that. |
| CL-7 to CL-10 (F3 implementation conventions; [protocol_clarifications.md](protocol_clarifications.md)) | **acknowledged by Researcher 1 as implementation clarifications** (12 Dec 2026, 18:03 IST) | Pre-fit documentation: recorded by Researcher 2 on 2026-12-12 before the real-data F3 run, and first committed with the F3 results in f4d44b0 (17:52:48 IST). Later review: acknowledged by Researcher 1 after reviewing f4d44b0, i.e. after he had seen the F3 results. |
| F3 conclusions | **accepted by Researcher 1** (12 Dec 2026, 18:03 IST) | See "Researcher 1 review of F3" below and the [F3 report](F3_results_report.md) §10. The F3 selection rule and the 60-test family are unchanged. |
| CL-11 to CL-17 (F5 implementation conventions) | **acknowledged and approved by Researcher 1 as implementation conventions** (12 Dec 2026, 19:48 IST) | Pre-scoring documentation: recorded by Researcher 2 before the real-data F5 scoring run, and committed with the F5 results in 9e023f4 (18:14 IST). Later review: acknowledged by Researcher 1 after reviewing 123a0e8, i.e. after he had seen the F5 results. F5 results retained unchanged; wording changes only (see below). |
| F4 design | **approved by Researcher 1 with amendments** (12 Dec 2026, 19:48 IST) | Review of design revision 2 (123a0e8). Amendments 1–7 are incorporated in [F4_design.md](F4_design.md) revision 3, which was committed before any real-data F4 fit. |
| F7 results | **accepted by Researcher 1 as computationally complete** (12 Dec 2026, 22:19 IST) | Review of the four F7 documents at 7fb9ecd. Documentation corrections only (physics-augmentation denominators, GX-ALL-noD named as finance QLIKE leader, regime-rule acceptance); no rerun. |
| PR #1 merge | **regular merge commit approved by Researcher 1** (12 Dec 2026, 22:19 IST), conditional on the corrections and the final integrity checks passing | Merged on GitHub by Researcher 2, not from the analysis session. |
| F7 plan | **approved in principle by Researcher 1, with six amendments** (12 Dec 2026, 21:41 IST) | Review of [F7_plan.md](F7_plan.md) at 8123f78. Amendments recorded in the plan's §0 before any F7 computation. Private D2–D5 forecast supplement received and verified against its manifest. |
| F6 results | **accepted by Researcher 1** (12 Dec 2026, 20:22 IST) | Review of [F6_results_report.md](F6_results_report.md) at 3efcf40. Five interpretive corrections applied to the report and the draft synthesis; no result changed and F6 was not rerun. F7 plan requested before any F7 computation. |
| F4 results | **accepted by Researcher 1 as computationally complete, with the documented validation exception** (12 Dec 2026, 20:20 IST) | Review of [F4_results_report.md](F4_results_report.md) at 56abc38, written before he saw F6. His six points are in the report's §10. No result changed, F4 was not rerun, and the frozen tolerances are unchanged. |

## Researcher 1 review of F3 (12 Dec 2026, 18:03 IST; reviewed commit f4d44b0)

Researcher 1 accepts the F3 conclusions:

1. After Holm over all 60 tests there is a **single rejection** (C2, absolute error, HAC lag 4; Holm p = 0.010), and it is **bandwidth-sensitive**: it is not rejected at lags 10, 20 or 40.
2. There is **no robust evidence that any advanced model is superior** to Gaussian GARCH(1,1) (C3 not rejected at any bandwidth).
3. The F3-selected model's **deterioration against GARCH(1,1) is descriptive** (worse on all three losses; not significant).
4. GARCH-t's pooled QLIKE improvement over GARCH(1,1) (0.467 vs 0.480) is **exploratory only**: it lies outside the primary family and is not a confirmatory finding.

The F3 selection rule (decision 4) and the 60-test primary family (decision 1) are **not altered** by this review.

Researcher 1's instructions in the same review: F4 uses Gaussian GARCH(1,1) as the primary conventional comparator, with a compact design that has explicit positivity constraints, leakage prevention, matched ablations and a prespecified treatment of unknown future physics features, sent for review before any real-data fitting; F5 proceeds under the existing risk protocol, with all remaining choices documented and frozen before scoring; the original holdout exclusion and the D0–D6 results are preserved.

## Researcher 1 review of F4 design revision 2 and F5 (12 Dec 2026, 19:48 IST; reviewed commit 123a0e8)

**F4.** Approved: Gaussian GARCH(1,1) as the comparator; the exponential variance-intercept formulation; the positivity constraints; training-only standardisation; matched estimation windows; independent Mathematica refits; the frozen future-feature policy as the primary approximation, with training-mean reversion as a descriptive sensitivity; the three physically motivated features. Amendments required before any real-data fit:

1. Distinguish the frozen-feature approximation from the exact conditional expectation under a stochastic feature model.
2. Extend the primary F4 family to **72 tests**: GX-H, GX-PE and GX-D against both B4 and GX-RV × three losses × four HAC bandwidths, one Holm correction. GX-RV vs B4, GX-ALL, leave-one-out and other sensitivities stay descriptive. The completed F2/F3 family is not reopened.
3. Describe the features as prespecified before F4 fitting, but not independent of earlier development findings; keep the F1 disclosure.
4. Correct the permutation-entropy order-4 wording: estimable at 252 observations, with greater finite-sample uncertainty.
5. Verify the Hurst timing against the combined snapshot's lineage (the original Hurst builder was unlagged; the combined pipeline shifted Hurst by one session).
6. Freeze optimiser starts, retry/failure criteria, the δ-bound tolerance and the secondary simulation mapping; add overflow/underflow checks; show that δ = 0 reproduces archived B4 under identical initialisation and constraints.

**F5.** CL-11 to CL-17 acknowledged and approved as implementation conventions. Results retained unchanged, with wording changes only ([F5 report](F5_results_report.md) §7). No additional F5 experiments or retrospective protocol changes.

Continue preserving the original holdout exclusion, the private-data policy and the frozen D0–D6 results. After the F4 amendments and validation, proceed with F4, then stop for review before F6.

## Researcher 1 review of F4 results (12 Dec 2026, 20:20 IST; reviewed commit 56abc38)

F4 is accepted as computationally complete, with the documented validation exception (the fold-1 B4 parameter-reproduction check). The six points to keep in the final synthesis are recorded in [F4_results_report.md](F4_results_report.md) §10. Instructions: proceed with F6; consolidate the finance and D0–D6 findings on the aligned scoring populations; keep the one-day F5 risk results separate from the five-day volatility leaderboard; preserve mapping differences, feature-timing differences, the original statistical families and all limitations; no additional training, no new architectures, no holdout access, no retrospective protocol change; then prepare the integration inventory, reproducibility report and scientific synthesis for joint review before any merge into main.

## Researcher 1 review of F6 results (12 Dec 2026, 20:22 IST; reviewed commit 3efcf40)

F6 is accepted. Interpretive corrections, applied to [F6_results_report.md](F6_results_report.md) and the draft F7 synthesis without changing any result:
1. The 32 severe Ridge/MLP misses lie outside the retrospective extreme subset, not necessarily in the observable calm regime.
2. The permutation-entropy distribution shift is a plausible partial explanation of GX-PE's calm-period over-forecasting, not a demonstrated causal one.
3. Weak correlation with RV22 does not establish incremental predictive information.
4. Diffusion scaling is computed from the log-price path reconstructed from signed returns, not from absolute returns.
5. Aggregate-based regime verification is kept distinct from independent per-origin membership verification.

The three F7 documents written before this review are marked as drafts. The next step is an F7 plan ([F7_plan.md](F7_plan.md)) for review before any F7 computation: descriptive only, no new training, architectures or experiments.

## Researcher 1 review of the F7 plan (12 Dec 2026, 21:41 IST; reviewed commit 8123f78)

Approved in principle, with amendments:
1. Retain all 71 aligned ML configurations and 20 eligible finance configurations (91-model joint leaderboard).
2. Correct the representative-panel count to 22 members (14 ML, 8 finance).
3. Include D5/P3 as the matched comparator when discussing P4's structural-regularisation benefit.
4. Verify regime-table coverage and distinguish archived aggregates from newly verified per-origin statistics.
5. Use documented numerical tolerances for cross-environment score reproduction.
6. Preserve every existing validation exception, mapping difference, feature-timing difference, original statistical family and the holdout exclusion.

He supplied the private D2–D5 forecast archives. The independent per-origin membership verification is preferred before F7 closes; if historical membership records are unavailable, reconstructed checks are distinguished from direct agreement with archived labels. He is checking whether the original XGBoost archives and independent membership references exist. No new training, refitting or inference is authorised. Stop for joint review before merging PR #1 into main. The repository is to be made private, retaining collaborator access (a GitHub setting for the repository owner; not changed from this session).

## Researcher 1 review of F7 results (12 Dec 2026, 22:19 IST; reviewed commit 7fb9ecd)

F7 is accepted as computationally complete. The score reproduction, supplementary checksums, 91-model leaderboard and regime verification were found satisfactory. Final documentation corrections, with no training, forecasting, inference, model development or F7 numerical rerun:
1. **Physics-augmentation summary.** Unevaluated matrix categories are not counted as configurations. Evaluated denominators and QLIKE improvements:
   - Ridge 15 (14 improve);
   - XGBoost tuned 9 (8) and fixed 9 (5);
   - MLP tuned 9 (1) and controlled 9 (4);
   - LSTM tuned 4 (0) and controlled 4 (0).
   The four GARCH-X physics arms are reported separately from the GX-RV control: 3 of 4 improve QLIKE numerically, and none improves RMSE or MAE. The unevaluated entries stay in `f7_physics_evidence.csv` as coverage information. Researcher 2 checked every number against the CSV, and all agree.
2. **Leaders.** The synthesis conclusion names GX-ALL-noD (QLIKE 0.4456) as the overall descriptive finance leaderboard leader. GX-ALL (0.4461) is the best principal physics-augmented arm.
3. **Regime rules.** The two historical regime rules (5 differing origins; maximum 18% regime-QLIKE sensitivity) are accepted as documented. The absence of a separate historical membership reference stays an explicit limitation and is not a merge blocker.
4. **Preserved.** All validation exceptions, original test families, mapping and feature-timing differences, the negative forecast and the holdout exclusion.
5. **Integrity checks.** The final inventory is regenerated, and the complete PR diff against `main` is verified: frozen D0–D6 artifacts unchanged, no private data.
6. **Repository.** Made private with collaborator access retained; done on GitHub by Researcher 2.

**Merge approval.** Researcher 1 approves a regular merge commit for PR #1, preserving the complete finance-branch history, conditional on items 1–5 passing. The merge is performed on GitHub by Researcher 2. This closes the computational research phase; the joint report and presentation follow.

## Data handling (confirmed 2026-12-12)

- The private handoff ZIP is outside the repository. No `.zip` file exists in the working tree, and none is tracked.
- Dated per-origin forecasts are written only to `results/tables/finance/private/`, which is gitignored.
- The original test period is never accessed. The snapshot ends at the 2023-03-21 cutoff, and the F0 data check confirms this.
- The D0–D6 ML research and its archived results are read-only references and are never modified.

## Reference

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1), 246–256. doi:10.1016/j.jeconom.2010.03.034 (verified via Crossref, 2026-12-12).

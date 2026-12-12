# F5: one-day VaR and ES on the development folds

Researcher 2, finance stream. Run 2026-12-12 on `research/financial-econometrics` under **protocol v1.0** (`risk_F5_outline`), with the implementation conventions **CL-11 to CL-17** ([protocol_clarifications.md](protocol_clarifications.md)). Those conventions were recorded before any real-data VaR/ES was computed. Researcher 1 acknowledged and approved them on 12 Dec 2026 at 19:48 IST, after reviewing this report (§7).

**Scope.** This run produces one-session VaR and ES of the loss L_{t+1} = −r_{t+1} at **95% (primary) and 99% (secondary)** for five models:
- historical simulation (500 sessions);
- EWMA 0.94 with Gaussian innovations;
- B4 GARCH(1,1) Gaussian;
- A1 GARCH(1,1)-t;
- the F3-selected model of each fold, with its own innovation law (A5 GED, A3 t, A1 t, A4 Gaussian).

**These backtests are model-adequacy diagnostics.** They are not part of the closed 60-test family, all p-values are unadjusted, and nothing here is confirmatory (CL-17).

**Relation to Researcher 1's review (12 Dec 2026, 18:03 IST).** That review, of the F3 commit f4d44b0, asked F5 to proceed under the existing risk protocol, with all remaining VaR/ES choices documented and frozen before scoring. That is the order followed here: CL-11 to CL-17 were written before the real-data scoring run and were not changed afterwards, and the results were committed in 9e023f4 (18:14 IST). Researcher 1 reviewed CL-11 to CL-17 later, at 19:48 IST (§7). The scoring was not rerun, and no result in §1–§5 changed.

## 1. Run integrity

- **Inputs.** The snapshot's SHA-256 is verified before parsing, and the audited folds agree with the independent plan.
- **Origins.** All 1,008 scoring origins except the last session (2023-03-21), whose r_{t+1} lies outside the snapshot. That leaves **1,007 origins: 252/252/252/251 by fold.** The test-period exclusion is unchanged.
- **Parameters.** The parametric models were refitted on the same training-only M windows. **Their parameters equal the committed F2/F3 estimates exactly** (maximum absolute deviation 0). B4's one-step variance equals F2's committed value to 4×10⁻¹⁶.
- **Synthetic validation** ([test_f5_synthetic.py](../../python/finance/test_f5_synthetic.py)): 42/42, run before any real-data scoring.
  - **Risk measures.** Quantiles and ES of the Gaussian, t and GED laws match Monte Carlo (≤ 1.5%), and GED with ν = 2 reproduces the Gaussian. The historical-simulation convention was checked on a known series, with no look-ahead.
  - **VaR tests.**
    - Kupiec size is 5.2% at 95% and 5.7% at 99%.
    - Conditional-coverage size is 6.2% at 95% and 2.5% at 99%.
    - The Christoffersen test detects clustered hits 99.6% of the time.
    - No transition is counted across folds or the purge gap.
    - The degenerate cases behave as defined: 0 log 0 = 0, and the test is "not defined" when no exceedance has a successor.
  - **Scoring rules.** Pinball and FZ0 are minimised at the true VaR/ES.
  - **ES tests.**
    - Size under the true model is 4.7% for McNeil–Frey and 6.0% for Z2.
    - Power against a Gaussian ES applied to t(6) data at 99% is 77% for McNeil–Frey and 59% for Z2.
    - The bootstrap is seeded and reproducible.
- **A finding from that validation (CL-13).** The asymptotic χ²(1) for Christoffersen's independence LR rejects i.i.d. hits **9.5% of the time at 95%** (1.9% at 99%), because there are only about 2–3 exceedance-to-exceedance pairs. As specified, the asymptotic p-values stay primary, and Monte Carlo p-values (Dufour 2006) are reported alongside them; the Monte Carlo version is correctly sized (6.0% and 6.3%). In the real results the two agree at the 5% level everywhere; the largest difference is the 99% historical-simulation independence test (asymptotic 0.020, Monte Carlo 0.006).
- **Runtime:** 118 s (10,000 replicates for every bootstrap and simulation).

## 2. VaR at 95% (primary): 1,007 origins, 50.4 expected exceedances

| Model | exceedances | rate | by fold | Kupiec p | Christoffersen independence p (MC) | conditional coverage p (MC) | mean VaR |
|---|---|---|---|---|---|---|---|
| HS 500 | 53 | 0.053 | 16/15/2/20 | 0.704 | 0.194 (0.205) | 0.414 (0.415) | 0.0218 |
| EWMA 0.94-N | 60 | 0.060 | 19/10/15/16 | 0.175 | 0.795 (0.799) | 0.439 (0.433) | 0.0202 |
| B4 GARCH-N | 71 | 0.071 | 19/16/14/22 | **0.005** | 0.625 (0.621) | **0.021** (0.020) | 0.0186 |
| A1 GARCH-t | 75 | 0.074 | 22/16/15/22 | **<0.001** | 0.834 (0.840) | **0.005** (0.004) | 0.0186 |
| F3 selected | 82 | 0.081 | 24/17/15/26 | **<0.001** | 0.876 (0.877) | **<0.001** (<0.001) | 0.0182 |

**Reading.**
- **The GARCH-family models exceed their 95% VaR too often** (7.1–8.1% against 5%). The independence tests fail to reject the absence of clustering (independence p ≥ 0.6). That does not prove the exceedances are independent, but it locates the detected failure in the level of coverage rather than in its timing.
- Historical simulation and EWMA have acceptable coverage, but for different reasons:
  - **HS** is slow. Its exceedances bunch in the turbulent and recovery folds (16, 15 and 20) and almost vanish in the calm fold 3 (2), the classic HS pattern, although the independence test across consecutive sessions fails to reject at 95%.
  - **Later finding (F6, added after Researcher 1's 20:20 review; no F5 result changed).** By observable volatility regime, HS500's overall 95% coverage (53 against 50.4) hides errors that cancel: 45 exceedances against 32.7 expected in the high regime, and 8 against 17.7 in low plus medium. See [F6_results_report.md](F6_results_report.md) §4.
  - **EWMA** reacts fast and has no mean reversion. Its forecasts are higher on average than the GARCH models' (mean VaR 0.0202 against 0.0186).
- **Why the GARCH models under-cover.** They mean-revert towards a long-run variance estimated on training windows that are calmer than some scoring periods. In addition, at 95% the unit-variance t quantile (≈ 1.58 for ν ≈ 5) lies *below* the Gaussian 1.645, so A1 has slightly more exceedances than B4. The zero-mean convention may contribute a little, but it is not tested here.

## 3. ES at 95% (primary) and joint scoring

| Model | mean ES | McNeil–Frey mean residual | MF p (one-sided) | Z2 | Z2 p | mean pinball (×10⁻³) | mean FZ0 |
|---|---|---|---|---|---|---|---|
| HS 500 | 0.0348 | 0.004 | 0.043 | 0.220 | 0.055 | 1.9055 | −3.2181 |
| EWMA 0.94-N | 0.0253 | 0.511 | <0.001 | 0.487 | <0.001 | 1.6307 | −3.4756 |
| B4 GARCH-N | 0.0233 | 0.369 | <0.001 | 0.663 | <0.001 | 1.5242 | −3.5462 |
| A1 GARCH-t | 0.0265 | 0.076 | 0.185 | 0.540 | <0.001 | 1.5266 | **−3.5698** |
| F3 selected | 0.0246 | 0.258 | 0.006 | 0.820 | <0.001 | 1.5254 | −3.5175 |

For pinball and FZ0, lower is better. The McNeil–Frey residuals are in units of σ, except for HS, which uses decimal losses (CL-15).

**Reading.**
- **Severity of losses beyond VaR.** The Gaussian models' ES is too small: on exceedance days the loss beyond ES averages 0.37σ (B4) and 0.51σ (EWMA), and McNeil–Frey rejects (p < 0.001).
- **A1's Student-t tail gets severity right** (mean residual 0.08σ, McNeil–Frey p = 0.19). Its Z2 still rejects (p < 0.001), because Z2 also penalises the excess number of exceedances from §2.
- **Joint VaR–ES scoring (FZ0).** **A1 GARCH-t scores best**, followed by B4, F3 selected, EWMA and HS.
- **Pinball (VaR alone).** B4, A1 and F3 selected are essentially tied, with HS clearly worst: models with poor unconditional coverage can still rank well on the quantile loss, because they track volatility.

## 4. VaR and ES at 99% (secondary): 10.1 expected exceedances

| Model | exceedances | by fold | Kupiec p | independence p (MC) | conditional coverage p (MC) | mean ES | MF p | Z2 (p) | mean pinball (×10⁻³) | mean FZ0 |
|---|---|---|---|---|---|---|---|---|---|---|
| HS 500 | 16 | 7/3/0/6 | 0.084 | **0.020 (0.006)** | **0.023** (0.012) | 0.0603 | 0.079 | 0.895 (0.001) | 0.7256 | −2.5054 |
| EWMA 0.94-N | 29 | 12/7/6/4 | **<0.001** | 0.834 (0.858) | **<0.001** | 0.0327 | <0.001 | 2.491 (<0.001) | 0.5597 | −2.7031 |
| B4 GARCH-N | 34 | 13/7/8/6 | **<0.001** | 0.122 (0.164) | **<0.001** | 0.0301 | 0.002 | 2.815 (<0.001) | 0.4805 | −2.8846 |
| A1 GARCH-t | 17 | 6/5/4/2 | **0.046** | 0.444 (0.548) | 0.098 (0.063) | 0.0405 | 0.347 | 0.722 (0.021) | **0.4416** | **−3.1413** |
| F3 selected | 21 | 8/5/4/4 | **0.003** | 0.343 (0.409) | **0.006** (0.002) | 0.0350 | 0.018 | 1.513 (<0.001) | 0.4693 | −2.8806 |

**Reading.**
- **At 99% the Gaussian tail fails badly:** EWMA and B4 have three times the expected exceedances (29 and 34 against 10.1).
- **A1 GARCH-t is the strongest parametric candidate descriptively, but it is not adequate at 99%:** Kupiec rejects (p = 0.046, with 17 exceedances against 10.1) and Z2 rejects (p = 0.021). Its conditional coverage test fails to reject (asymptotic p = 0.098; Monte Carlo p = 0.063), and McNeil–Frey fails to reject its ES severity (p = 0.35).
- **A1 also has the best pinball and FZ0 scores at 99%.** That ranking is exploratory and unadjusted.
- **HS** has acceptable unconditional coverage, but its exceedances cluster (independence p = 0.02; Monte Carlo 0.006): none of the 16 falls in the calm fold 3.
- **F3 selected** inherits its candidates' tails. Its fold-4 model (EGARCH-N) and fold-1 model (EGARCH-GED) have thinner tails than t, and it fails at 99%.

## 5. Descriptive comparisons with B4 (pinball and FZ0; HAC DM, unadjusted, not in any family)

The difference is d = loss(model) − loss(B4); a negative value favours the model.

| Level | Model | Loss | mean difference | p, lags 4 / 10 / 20 / 40 |
|---|---|---|---|---|
| 95% | A1 GARCH-t | FZ0 | −0.024 | 0.026 / 0.027 / 0.030 / 0.012 |
| 95% | A1 GARCH-t | pinball | +2.4×10⁻⁶ | 0.677 / 0.690 / 0.665 / 0.606 |
| 95% | F3 selected | FZ0 | +0.029 | 0.598 / 0.590 / 0.577 / 0.576 |
| 95% | EWMA 0.94-N | FZ0 | +0.071 | 0.081 / 0.101 / 0.122 / 0.140 |
| 95% | HS 500 | FZ0 | +0.328 | 0.022 / 0.060 / 0.085 / 0.089 |
| 99% | A1 GARCH-t | FZ0 | −0.257 | 0.006 / 0.006 / 0.006 / 0.003 |
| 99% | A1 GARCH-t | pinball | −3.9×10⁻⁵ | 0.064 / 0.086 / 0.102 / 0.082 |
| 99% | F3 selected | FZ0 | +0.004 | 0.981 / 0.981 / 0.982 / 0.982 |
| 99% | EWMA 0.94-N | FZ0 | +0.182 | 0.158 / 0.187 / 0.221 / 0.260 |
| 99% | HS 500 | FZ0 | +0.379 | 0.316 / 0.374 / 0.371 / 0.355 |

All 16 rows, including the pinball rows not shown here, are in `f5_results.json`.

## 6. Summary

1. **Coverage.** At 95%, every GARCH-family model under-covers (7–8% exceedances), and Kupiec rejects for all except HS and EWMA. At 99%, A1 GARCH-t and HS come closest to nominal coverage, but Kupiec still rejects A1 (p = 0.046) and HS clusters.
2. **Tail severity.** Gaussian ES is too small at both levels (McNeil–Frey p ≤ 0.002 for EWMA and B4). McNeil–Frey fails to reject Student-t ES (A1) at either level; Z2, which also reflects exceedance frequency, rejects it at both.
3. **Joint scoring.** A1 GARCH-t has the best FZ0 at both levels, and its difference from B4 has p ≈ 0.01–0.03 at 95% and ≈ 0.006 at 99%. These comparisons are **exploratory and unadjusted**: they are outside any test family and are not confirmatory evidence of superiority. A1 is the strongest descriptive parametric risk candidate, but it is not adequate at 99%, where Kupiec and Z2 reject.
4. **Volatility forecasts versus risk forecasts.** For 5-day volatility (F2/F3), heavy tails gave no significant gain over Gaussian GARCH. For one-day tail risk, the Student-t innovation law matters clearly. **The F3 selection rule, built for volatility QLIKE, does not choose good risk models.**

**Limitations.**
- Expected exceedances are only about 50 at 95% and about 10 at 99%, so the 99% tests have little power and their asymptotic approximations are rough (see the Monte Carlo columns).
- All parametric models use a zero conditional mean and parameters frozen per fold; refitting within folds might change coverage, but it is not part of the protocol.
- Fold 2 (2020) and fold 4 drive most of the exceedances.
- **Failing to reject is not evidence of adequacy.** In particular, an independence test that fails to reject does not show that exceedances are independent; with 2–3 exceedance pairs at 99% these tests have little power.
- **McNeil–Frey bootstrap assumption.** The bootstrap treats the exceedance residuals as independent and identically distributed under the null (CL-15). Residuals from different volatility regimes, or serially dependent ones, would make its p-values approximate.
- **Z2 simulation assumption.** Each Z2 scenario draws every origin's loss independently from that origin's predictive law (CL-16). It ignores parameter-estimation uncertainty and any dependence between origins beyond what the forecasts themselves carry.
- These are development-period diagnostics only.

## 7. Researcher 1 review (12 Dec 2026, 19:48 IST; reviewed commit 123a0e8)

- CL-11 to CL-17 are acknowledged and approved as implementation conventions. They were documented before scoring (§1); the acknowledgement came later, after Researcher 1 had seen these results.
- The F5 results are retained unchanged. No additional F5 experiments and no retrospective protocol change are required.
- Wording changes made at his request, and nothing else: independence tests are described as failing to reject clustering, not as proving independence (§2, §6); the bootstrap and independent-origin simulation assumptions are listed as limitations (§6); A1 GARCH-t is the strongest descriptive parametric risk candidate but not adequate at 99%, because Kupiec and Z2 reject (§4, §6); its FZ0 superiority is exploratory and unadjusted (§4, §6).

## 8. Files

Committed (aggregate only):
- `python/finance/f5_risk.py`, `test_f5_synthetic.py`, `run_f5.py`
- `results/tables/finance/f5_python_synthetic.json`
- `results/tables/finance/f5_results.json`
- `docs/finance/protocol_clarifications.md` (CL-11 to CL-17)

Private (gitignored):
- `results/tables/finance/private/f5_forecasts.csv`, the dated per-origin VaR, ES and next-day losses.

Reproduce (requires the private F2 and F3 outputs):

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f5_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/run_f5.py
```

## References

- Acerbi, C. and Szekely, B. (2014). Backtesting expected shortfall. *Risk*, December 2014. (A magazine article with no Crossref DOI; the citation details were not verified.)
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review* 39(4), 841–862. doi:10.2307/2527341
- Dufour, J.-M. (2006). Monte Carlo tests with nuisance parameters. *Journal of Econometrics* 133(2), 443–477. doi:10.1016/j.jeconom.2005.06.007
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2), 73–84. doi:10.3905/jod.1995.407942
- McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series. *Journal of Empirical Finance* 7(3–4), 271–300. doi:10.1016/S0927-5398(00)00012-8
- Patton, A. J., Ziegel, J. F. and Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and value-at-risk). *Journal of Econometrics* 211(2), 388–413. doi:10.1016/j.jeconom.2018.10.008

DOIs, volumes and pages were verified against Crossref on 2026-12-12, except Acerbi and Szekely (2014), as noted. The Efron and Tibshirani (1993) bootstrap reference in CL-15 is a book.

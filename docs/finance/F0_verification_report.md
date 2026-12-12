# F0: environment and methodology verification (finance stream)

Researcher 2, financial econometrics and risk. Prepared 2026-12-11 on branch `research/financial-econometrics` from parent `3963df4`. Nothing in this report uses S&P 500 observations. Every numerical result below comes from simulated data. The frozen design is in [f_protocol.json](../../python/finance/f_protocol.json). It takes effect when this review is approved.

## 1. Repository state

| Item | Value |
|---|---|
| Remote | `RishiVyas89/physics-informed-financial-ml`, one branch (`main`) |
| Parent | `3963df447ce0519901f3facc5392f32aace6b57c` (consolidated D6 synthesis) |
| Verified ML checkpoint | `52658e5` is an ancestor of the parent |
| Work branch | `research/financial-econometrics`, local only and not pushed |
| Local `main` before F0 | `02bd829`, 12 commits behind; fast-forwarded with approval |

Researcher 1 has pushed five more commits since the checkpoint: physics MLP ablations, conventional and physics LSTMs, physics-guided networks, and the D6 consolidation.

## 2. Existing finance work and duplication

There is no GARCH, VaR or ES code in the repository, and no `.wl` files. The overlap that matters:

- `docs/d7_finance_stream_handoff.md` lists the evidence Researcher 1 expects from this stream: estimand, units, specifications, estimation settings, a per-origin forecast ledger, and inference conventions. The protocol fields map to that list.
- Naive and HAR baselines already exist (`quick_baseline_har.py`, ML baselines), so they are left out of the F2 set. The historical-volatility benchmark is the scaled trailing RV22, which is a different object.
- The regime definitions (D4/D6-C terciles, 140 retrospective extreme origins) and all inference code (`dm_test`, `block_means`, `holm` in `python/validate_xgboost_physics.py`) will be imported, not rewritten.
- The two existing Mathematica notebooks cover data collection/EDA and feature engineering. F1 will build on them instead of repeating them.

## 3. Data availability and integrity

**Resolved 2026-12-11.** Researcher 1 sent a private handoff (a zip containing the snapshot, eight forecast archives, a README, fold definitions and a SHA-256 manifest). It was extracted outside the repository and verified before any parsing:

- The snapshot's SHA-256 is `7b85f7ac…c37c29`, exactly the expected value.
- All 20 manifest entries match on size and SHA-256.
- Independently of the manifest, the snapshot and all eight forecast archives match the hashes already recorded in the repository's tracked reproducibility JSON files.
- The six aggregate tables in the handoff are byte-identical to the tracked copies. `feature_dictionary.csv` differs only by Windows line endings.

The nine private files were copied to their usual gitignored locations, which were empty, so nothing was overwritten. No financial model has been fitted.

[verify_f0_data.py](../../python/finance/verify_f0_data.py) runs in the original `.venv` and reuses the audited `load_matched_data` and `folds`. **All 42 checks pass** (`results/tables/finance/f0_data_verification.json`, which holds aggregate values and positions only, no dates):

| Check | Result |
|---|---|
| Checksum before parse; shape; columns | 2,990 × 28, including `Close`, `r`, `RV5_past`, `RV5_target`, `split` |
| Dates and split labels | Unique, increasing, last date = cutoff. 2,429 train, 556 val, 5 purged (positions 2429–2433, contiguous) |
| Return series | `r` finite in all 2,990 rows. r = Δ log Close to 1.0×10⁻¹⁶ |
| Consecutive-session identities | RV5_past[p] = sqrt(Σ r²) to 3.9×10⁻¹⁶; RV5_target[p] = RV5_past[p+5] exactly for p ≤ 2984. The last five targets cannot be checked inside the snapshot (inherited limitation). |
| Calendar gaps between rows | 2,341 × 1 day, 539 × 3, 28 × 2, 80 × 4, 1 × 5. These are weekends, holidays and one multi-day market closure. No rows are missing and nothing is bridged. |
| Matched sample and folds | 2,502 rows. Inner train, inner validation, outer train and scoring sizes all as specified. Scoring positions 1977–2228, 2229–2485, 2486–2737, 2738–2989 |
| Information timing | Every fold has exactly 6 sessions between the last training origin and the first scoring origin, so the M estimation window ends at the session just before the first scoring origin |
| Gaps inside scoring | Fold 2 contains the 5 purge sessions as one gap. They have observed returns and will be passed through by the variance filter. Other folds have none. |
| Return history | The first matched origin is position 483, so **483 sessions of return history precede the matched sample**. Returns are finite over the whole span the filter will use (483–2989) and from position 0 for the L window. |

## 4. Forecast references

| Reference | Status |
|---|---|
| Ridge E0 (`results/tables/diffusion_combined/diffusion_walk_forward_predictions.csv`, tracked) | Available. 1,008 unique dates, 252 per fold, latest date 2023-03-21. RMSE 0.014593, MAE 0.008342 and QLIKE 0.839942 reproduce exactly. |
| XGBoost X0, X1 and both X1–X10 physics panels | Restored privately. All 22 forecast sets align with the 1,008 origins on date, fold and target (maximum target difference 0). X0 0.016413 / 0.008632 / 0.707559 and X1 0.016437 / 0.008622 / 0.749262 reproduce. |
| MLP D1 five-seed ensemble | Restored privately. The ensemble equals the mean of the five seeds exactly, and session positions match. 0.016340 / 0.009127 / 0.653591 reproduces, as does the tracked `d1_pooled_scores.csv` (to 9×10⁻¹⁷). |
| Regime tables (D1–D5) | Aggregate tables tracked. The retrospective extreme subset reproduces 140 origins with or without the D4 19-origin rule. |

Scoring folds run from 2019-03-14 to 2020-03-12, 2020-03-13 to 2021-03-19, 2021-03-22 to 2022-03-18, and 2022-03-21 to 2023-03-21. Fold 2 starts in the March 2020 crash, so fold 1's estimation window has no crash data.

## 5. Mathematica

- Mathematica **13.0.1** works from the command line with `"C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script file.wl`.
- Wolfram 14.2 is installed but **not activated**. `wolframscript` uses 14.2 by default and fails with a licence error, so the 13.0 kernel is called directly and no wolframscript configuration was changed.
- The functions checked in the kernel were `GARCHProcess[κ, {α}, {β}]`, `EstimatedProcess` (whose default estimator is MaximumConditionalLikelihood), `WeakStationarity` and `TimeSeriesForecast`.
- **`TimeSeriesForecast` on a fitted GARCH process returns the conditional mean (zero), not the conditional variance.** Mathematica's built-in forecast is therefore never used as a volatility forecast. Variance paths come from an explicit recursion.

## 6. Python environment

- **Python is 3.13.3.** The 3.14.6 interpreter used for `.venv-dl` is on Researcher 1's machine, not this one, and `.venv-dl` does not exist here.
- `.venv-finance` was created with 3.13.3. It contains `arch` 9.0.0, with NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6 and statsmodels 0.15.0 pinned to `requirements.txt`. Everything installed from wheels, and `pip check` is clean.
- pip first installed a pre-release `wrapt` (2.6.0.dev1). It was replaced with the stable 2.5.0 used in `.venv`, and the other shared dependencies were matched to `.venv` as well.
- `.venv` and `requirements.txt` are unchanged. Recreation commands are in [requirements-finance.txt](../../requirements-finance.txt).

Pinned library versions match, but the interpreter differs from Researcher 1's 3.14.6. Results should agree numerically. Byte-identical files across the two machines are not guaranteed.

## 7. Synthetic smoke tests

**Python**, [test_f0_synthetic.py](../../python/finance/test_f0_synthetic.py), checked against `arch` and an independent NumPy implementation ([garch_core.py](../../python/finance/garch_core.py)): **23 of 23 checks pass** (`results/tables/finance/f0_python_synthetic.json`).

| Check | Result |
|---|---|
| Variance recursion vs `arch` at fixed parameters | Max relative difference 8×10⁻¹⁶ once arch's start value is matched (below) |
| Log-likelihood vs `arch` | Equal to within 10⁻⁹ relative |
| Own QMLE vs `arch` fit (n = 20,000) | Maximum parameter gap 1.4×10⁻⁷ |
| Recovery, n = 20,000 (ω, α, β = 0.02, 0.08, 0.90) | Estimates within 0.71 robust standard errors |
| Recovery, Monte Carlo, n = 1,500, 200 runs | Median (0.0217, 0.0768, 0.8995). 5–95% ranges: α 0.054–0.102, β 0.854–0.928. No convergence failures. |
| Five-step forecast: own recursion vs `arch` vs 200k-path Monte Carlo | Exact match; Monte Carlo within 0.1 standard errors |
| Long-horizon convergence | Converges to ω/(1−α−β) |
| Shock decay | Excess variance decays by exactly α+β per step; half-life 34.3 sessions at α+β = 0.98 |
| No look-ahead | Forecasts up to the origin are bit-identical after altering or deleting all later returns, in both the own filter and `arch` |
| Start-value sensitivity | A 100× change in σ²₀ fades below 10⁻⁶ relative after 159 sessions |
| ARCH(1), EWMA, GARCH-t, GJR, EGARCH | Recursions match `arch`. Parameters recovered (t ν̂ = 5.5 for true 6). GJR multi-step uses E[I(z<0)z²] = ½. EGARCH simulated forecasts: 10k vs 100k paths differ by 0.1%, and an independent 400k-path simulation agrees. |
| Units | Fitting percent returns and dividing the variance by 10⁴ equals fitting decimal returns |
| Mapping gap | sqrt(E Σr²) = 1.670 vs E sqrt(Σr²) = 1.570 (6% Jensen gap) |

`arch`'s start value turned out to be **σ²₀ = ω + (α + γ/2 + β)·backcast**, where the backcast is a 0.94-weighted mean of the first 75 squared returns. The backcast stands in for both the pre-sample squared shock and the pre-sample variance, so σ²₀ depends on the parameters. This is now coded explicitly (`garch_core.arch_start`) and recorded in the protocol.

**Mathematica**, [F0_synthetic_garch.wl](../../mathematica/finance/F0_synthetic_garch.wl): **11 of 11 checks pass** (`f0_mathematica_synthetic.json`). This was executed in the Mathematica 13.0.1 kernel, not only checked in Python. The script covers:
- the compiled recursion and positivity
- the GARCHProcess stationary variance
- its own Gaussian likelihood fit (FindMinimum) and `EstimatedProcess`
- analytic five-step forecasts vs a 200k-path simulation
- long-horizon convergence and half-life
- the TimeSeriesForecast result above
- no look-ahead

FindMinimum (InteriorPoint) hit its 500-iteration limit with feasibility and KKT residuals of order 10⁻¹⁰–10⁻⁹, just short of its strict 10⁻¹⁰ tolerance, and issued a warning. The cross-check below shows the optimum is still correct.

**Mathematica vs Python** on the same synthetic series, n = 3,000 ([compare_f0_mathematica.py](../../python/finance/compare_f0_mathematica.py)):

| Fit | ω | α | β |
|---|---|---|---|
| Mathematica, own likelihood (σ²₀ = mean ε²) | 0.0155938 | 0.0694977 | 0.9129558 |
| Python, own likelihood (same convention) | 0.0155938 | 0.0694977 | 0.9129559 |
| Mathematica `EstimatedProcess` | 0.0155920 | 0.0695119 | 0.9129525 |
| `arch` (arch start value) | 0.0155865 | 0.0694827 | 0.9129596 |

- With the same likelihood and start value, the two languages agree to 7×10⁻⁸. Their likelihoods at the Mathematica optimum differ by 2×10⁻¹¹.
- The documentation does not state `EstimatedProcess`'s start-value convention, and its result differs by about 1.4×10⁻⁵. F2 cross-checks will therefore use the explicit Mathematica likelihood, not `EstimatedProcess`.
- Differences between start-value conventions are of the same order (about 1.5×10⁻⁵) and should be read as finite-sample start-up effects, not disagreement.

## 8. Candidate models: meaning, assumptions, limits

All models have zero mean, ε_t = σ_t z_t, with z_t i.i.d., mean zero and unit variance.

- **Historical volatility (B1).** Five-session forecast = sqrt(5/22)·RV22_past. This is a random walk on recent variance: no mean reversion, no estimation, and it reacts slowly after shocks.
- **EWMA (B2).** σ²_t = λσ²_{t−1} + (1−λ)ε²_{t−1}, with λ = 0.94 (RiskMetrics). It is an integrated GARCH with ω = 0, so it has no finite unconditional variance and its multi-step forecasts stay flat. A training-only maximum-likelihood λ is a secondary variant.
- **ARCH(1) (B3; Engle 1982).** Only one lag of the squared shock, so the implied memory is very short. It is included as the historical root of the family and as a check on whether the GARCH term matters.
- **GARCH(1,1) (B4; Bollerslev 1986).**
  - Positivity needs ω > 0, α ≥ 0, β ≥ 0. Covariance stationarity needs α+β < 1.
  - Unconditional variance ω/(1−α−β); shock half-life ln 0.5 / ln(α+β).
  - Memory decays exponentially. A high α+β therefore does **not** mean long-range dependence or a Hurst exponent above ½.
  - Gaussian QMLE stays consistent when innovations are non-normal (Bollerslev and Wooldridge 1992; Lee and Hansen 1994; Lumsdaine 1996; Francq and Zakoïan 2004), with robust standard errors.
- **GARCH-t (A1; Bollerslev 1987).** Standardised Student-t innovations with ν > 2, so the variance is finite. This changes the likelihood and the tail quantiles. With unit-variance scaling, the variance forecasts follow the same recursion.
- **GJR-GARCH (A2/A3; Glosten, Jagannathan and Runkle 1993).** Adds γ·I(ε<0)·ε² to model leverage. The constraint α+γ ≥ 0 keeps the shock response to negative returns non-negative. For symmetric innovations, persistence is α+γ/2+β, because E[I(z<0)z²] = ½.
- **EGARCH (A4/A5; Nelson 1991).**
  - Works on ln σ², so the variance is positive without any sign constraints.
  - The shock enters through the standardised z: magnitude via α(|z|−E|z|) and sign via γz, so γ < 0 represents leverage.
  - Persistence is β in log-variance space and is not comparable to α+β in GARCH.
  - There is no closed-form multi-step forecast for E[σ²], so forecasts are simulated.

Cross-cutting limits:
- The fold-size Monte Carlo (n = 1,500) shows wide sampling ranges and a strong negative correlation between ω and β. Differences in parameters between folds will be described, not tested.
- The models are univariate and daily, and nothing here is a physical mechanism.

## 9. Return-history, estimation and state-update policy (frozen on approval)

Notation: P_T is the session position of the last training origin and P₀ is the first matched origin.

- **Estimation, primary M:** returns r[P₀ … P_T+5]. These are exactly the returns contained in the training labels, the same information the ML models received through their targets.
- **Estimation, sensitivity L:** returns r[1 … P_T+5]. Labelled separately and kept out of the primary test family.
- **Refits:** parameters are fitted once per inner fold (for selection) and once per outer fold (for scoring), on an expanding window, then frozen.
- **State updates:** within a block, the recursion runs forward through every observed session up to the origin t. That includes the 5 purge-gap sessions and sessions missing from the matched sample. This is filtering with frozen parameters, not refitting.
- **Missing returns:** a missing return inside any window stops the run. Gaps are never bridged and rows are never compressed.
- **Never used:** returns after t, realised targets, future physics features and full-sample regime labels.
- **Units:** estimate on 100·r; divide variance forecasts by 10⁴. No annualisation, matching the ML target units.

## 10. Multi-step forecast

- **Primary:** RV5̂ = sqrt(Σ_{h=1..5} E[σ²_{t+h}|F_t]), the square root of the expected cumulative squared return. It is analytic for ARCH, GARCH, GJR and EWMA, and simulated for EGARCH (10,000 paths with a fixed seed rule).
- **Secondary, prespecified:** E[sqrt(Σr²)] by simulation, reported separately.
- Expected cumulative squared return, its square root, and expected realised volatility are different quantities; on the synthetic GARCH the gap is about 6%. The primary mapping is fixed now and will not be switched after outer scoring.
- The zero-mean choice affects the target by only about 5μ² ≈ 10⁻⁶ against a typical Σr² ≈ 5×10⁻⁴.

## 11. Model-selection protocol

- The candidate set is fixed: five F2 benchmarks and five F3 variants.
- For each outer fold, the "F3 selected" model is the A1–A5 variant with the lowest inner-validation variance QLIKE. Ties go to fewer parameters.
- AIC and BIC are computed on training data only and reported as descriptive diagnostics, never for selection.
- No specification is added after outer results have been seen.
- If a model fails to converge from all three prespecified starting values, it is marked failed for that fold, with no substitute model.

## 12. Statistical evaluation

- **Metrics:** raw RMSE and MAE, plus variance QLIKE with the 10⁻⁶ floor applied to QLIKE only; floor hits are counted. This matches D6-A.
- **Inference:** the existing session-aware Bartlett DM test (lags 4, 10, 20, 40), the paired moving block bootstrap (lengths 5/20/60, 5,000 replicates, seed 42) and Holm correction, imported unchanged.
- **Loss differential:** d = loss(econometric model) − loss(reference), so a negative value favours the econometric model.
- **Proposed primary family: 60 tests** (5 comparisons × 3 losses × 4 lags):

| ID | Model | Reference |
|---|---|---|
| C1 | GARCH-N | Ridge E0 |
| C2 | GARCH-N | EWMA94 |
| C3 | F3-selected | GARCH-N |
| C4 | F3-selected | Ridge E0 |
| C5 | F3-selected | MLP ensemble (needs the private MLP forecasts) |

Everything else is descriptive. These are repeated development-period analyses, so the results are exploratory.

## 13. Risk validation (F5 outline)

- **Loss and horizon:** L_{t+1} = −r_{t+1}, one day ahead, over the 1,008 scoring origins minus the last one, whose next return is outside the snapshot (expected n = 1,007).
- **Levels:** 95% primary and 99% secondary, giving about 50 and 10 expected exceedances.
- **Models:** historical simulation over 500 sessions, EWMA-N, GARCH-N, GARCH-t and F3-selected.
- **VaR tests:**
  - Kupiec POF test.
  - Christoffersen independence and conditional coverage tests, counting transitions only between consecutive sessions within one fold.
  - Pinball loss.
  - Degenerate cases: 0·log 0 is treated as 0, and an undefined independence statistic is reported as undefined.
- **ES checks:** FZ0 joint loss (Patton, Ziegel and Chen 2019), the McNeil–Frey exceedance-residual bootstrap test and Acerbi–Székely Z2 (secondary).
- **Scope:** five-session risk forecasts are a later extension that has to deal with overlapping horizons. This is academic forecast validation, not trading.

## 14. Literature (verified)

Every DOI below was resolved through the Crossref API on 2026-12-11, and the authors, title, journal, volume and pages were checked against the record. For JSTOR-registered articles, Crossref lists only the first page, so their end pages were not checked. Two items could not be matched in Crossref and are listed separately.

**ARCH/GARCH family and estimation**
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica* 50(4), 987–1007. doi:10.2307/1912773
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics* 31(3), 307–327. doi:10.1016/0304-4076(86)90063-1
- Engle, R. F. and Bollerslev, T. (1986). Modelling the persistence of conditional variances. *Econometric Reviews* 5(1), 1–50. doi:10.1080/07474938608800095
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *Review of Economics and Statistics* 69(3), 542–547. doi:10.2307/1925546
- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. *Econometrica* 59(2), 347–370. doi:10.2307/2938260
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance* 48(5), 1779–1801. doi:10.1111/j.1540-6261.1993.tb05128.x
- Engle, R. F. and Ng, V. K. (1993). Measuring and testing the impact of news on volatility. *Journal of Finance* 48(5), 1749–1778. doi:10.1111/j.1540-6261.1993.tb05127.x
- Bollerslev, T. and Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances. *Econometric Reviews* 11(2), 143–172. doi:10.1080/07474939208800229
- Lee, S.-W. and Hansen, B. E. (1994). Asymptotic theory for the GARCH(1,1) quasi-maximum likelihood estimator. *Econometric Theory* 10(1), 29–52. doi:10.1017/S0266466600008215
- Lumsdaine, R. L. (1996). Consistency and asymptotic normality of the quasi-maximum likelihood estimator in IGARCH(1,1) and covariance stationary GARCH(1,1) models. *Econometrica* 64. doi:10.2307/2171862 (title, journal and year from a Crossref search; the direct DOI lookup was rate-limited)
- Francq, C. and Zakoïan, J.-M. (2004). Maximum likelihood estimation of pure GARCH and ARMA-GARCH processes. *Bernoulli* 10(4), 605–637. doi:10.3150/bj/1093265632

**Stylized facts, long memory and statistical physics**
- Mandelbrot, B. (1963). The variation of certain speculative prices. *Journal of Business* 36(4), 394–419. doi:10.1086/294632
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance* 1(2), 223–236. doi:10.1080/713665670
- Ding, Z., Granger, C. W. J. and Engle, R. F. (1993). A long memory property of stock market returns and a new model. *Journal of Empirical Finance* 1(1), 83–106. doi:10.1016/0927-5398(93)90006-D
- Lo, A. W. (1991). Long-term memory in stock market prices. *Econometrica* 59(5), 1279–1313. doi:10.2307/2938368
- Baillie, R. T., Bollerslev, T. and Mikkelsen, H. O. (1996). Fractionally integrated generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics* 74(1), 3–30. doi:10.1016/S0304-4076(95)01749-6
- Mantegna, R. N. and Stanley, H. E. (1995). Scaling behaviour in the dynamics of an economic index. *Nature* 376, 46–49. doi:10.1038/376046a0
- Liu, Y., Gopikrishnan, P., Cizeau, P., Meyer, M., Peng, C.-K. and Stanley, H. E. (1999). Statistical properties of the volatility of price fluctuations. *Physical Review E* 60(2), 1390–1400. doi:10.1103/PhysRevE.60.1390
- Gopikrishnan, P., Plerou, V., Amaral, L. A. N., Meyer, M. and Stanley, H. E. (1999). Scaling of the distribution of fluctuations of financial market indices. *Physical Review E* 60(5), 5305–5316. doi:10.1103/PhysRevE.60.5305
- Lux, T. and Marchesi, M. (1999). Scaling and criticality in a stochastic multi-agent model of a financial market. *Nature* 397, 498–500. doi:10.1038/17290
- Peng, C.-K., Buldyrev, S. V., Havlin, S., Simons, M., Stanley, H. E. and Goldberger, A. L. (1994). Mosaic organization of DNA nucleotides. *Physical Review E* 49(2), 1685–1689. doi:10.1103/PhysRevE.49.1685 (origin of DFA)
- Bandt, C. and Pompe, B. (2002). Permutation entropy: a natural complexity measure for time series. *Physical Review Letters* 88(17), 174102. doi:10.1103/PhysRevLett.88.174102
- Zunino, L., Zanin, M., Tabak, B. M., Pérez, D. G. and Rosso, O. A. (2009). Forbidden patterns, permutation entropy and stock market inefficiency. *Physica A* 388(14), 2854–2864. doi:10.1016/j.physa.2009.03.042

**Volatility forecast evaluation**
- Andersen, T. G. and Bollerslev, T. (1998). Answering the skeptics: yes, standard volatility models do provide accurate forecasts. *International Economic Review* 39(4), 885–905. doi:10.2307/2527343
- Andersen, T. G., Bollerslev, T., Diebold, F. X. and Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica* 71(2), 579–625. doi:10.1111/1468-0262.00418
- Hansen, P. R. and Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics* 20(7), 873–889. doi:10.1002/jae.800
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics* 7(2), 174–196. doi:10.1093/jjfinec/nbp001
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1), 246–256. doi:10.1016/j.jeconom.2010.03.034 (why QLIKE and MSE stay robust when realised variance is a noisy proxy)
- Gneiting, T. (2011). Making and evaluating point forecasts. *Journal of the American Statistical Association* 106(494), 746–762. doi:10.1198/jasa.2011.r10138
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics* 13(3), 253–263. doi:10.1080/07350015.1995.10524599
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. doi:10.2307/1913610
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241. doi:10.1214/aos/1176347265

**Tests used in F1 diagnostics**
- Dickey, D. A. and Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA* 74(366a), 427–431. doi:10.1080/01621459.1979.10482531
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. and Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics* 54(1–3), 159–178. doi:10.1016/0304-4076(92)90104-Y
- Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297–303. doi:10.1093/biomet/65.2.297

**VaR and ES**
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2), 73–84. doi:10.3905/jod.1995.407942
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review* 39(4), 841–862. doi:10.2307/2527341
- McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance* 7(3–4), 271–300. doi:10.1016/S0927-5398(00)00012-8
- Engle, R. F. and Manganelli, S. (2004). CAViaR: conditional autoregressive value at risk by regression quantiles. *Journal of Business and Economic Statistics* 22(4), 367–381. doi:10.1198/073500104000000370
- Fissler, T. and Ziegel, J. F. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics* 44(4), 1680–1707. doi:10.1214/16-AOS1439
- Nolde, N. and Ziegel, J. F. (2017). Elicitability and backtesting: perspectives for banking regulation. *Annals of Applied Statistics* 11(4), 1833–1874. doi:10.1214/17-AOAS1041
- Patton, A. J., Ziegel, J. F. and Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *Journal of Econometrics* 211(2), 388–413. doi:10.1016/j.jeconom.2018.10.008

**Not verified through Crossref (check manually before citing)**
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70. The JSTOR DOI did not resolve during F0.
- Acerbi, C. and Székely, B. (2014). Backtesting expected shortfall. *Risk*, December 2014. This is a magazine article with no DOI, and no Crossref match was found.

**Software documentation** (all URLs returned HTTP 200 on 2026-12-11)
- arch: https://bashtage.github.io/arch/ (volatility processes, forecasting)
- Wolfram Language: reference.wolfram.com/language/ref/ pages for GARCHProcess, EstimatedProcess and TimeSeriesForecast
- statsmodels: `het_arch` (ARCH-LM)

**Synthesis for this project.** GARCH(1,1) is hard to beat out of sample (Hansen and Lunde 2005), which makes it a demanding benchmark for the ML models. QLIKE is the right primary loss when realised variance is only a noisy proxy for true variance (Patton 2011). Two points matter for physics claims in F4:
- **Volatility persistence is not long memory.** Slowly decaying autocorrelation in |r| (Ding, Granger and Engle 1993; Liu et al. 1999) can come from genuine long memory (FIGARCH) or from short-memory GARCH with persistence near 1. Over finite windows, the DFA Hurst exponents of |r| cannot separate the two, so α+β must not be read as a Hurst exponent.
- **VaR exceedances are not enough to validate ES.** ES is not elicitable on its own but is jointly elicitable with VaR (Fissler and Ziegel 2016), so ES is scored with joint VaR–ES losses.

## 15. Repository layout

| Path | Contents | Tracked? |
|---|---|---|
| `python/finance/` | code and protocol | yes |
| `mathematica/finance/` | `.wl` scripts; notebooks with no embedded data | yes |
| `docs/finance/` | reports | yes |
| `results/tables/finance/` | aggregate and synthetic tables | yes |
| `results/tables/finance/private/` | dated forecasts and diagnostics | no (gitignored now) |
| `results/models/finance/` | fitted models | no (covered by `results/models/`) |
| `results/figures/finance/` | figures with aggregate or synthetic content only | yes |

Execution order for F0. The first three use synthetic data only; the last reads the private snapshot and archives:

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f0_synthetic.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F0_synthetic_garch.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f0_mathematica.py
.\.venv\Scripts\python.exe python/finance/verify_f0_data.py
```

## 16. Blockers and concerns

1. **Resolved: the snapshot and private forecasts** arrived and passed all checks (§3–4). The handoff zip is still in the repository root, **not gitignored**, and should be moved outside the project.
2. **The interpreter differs** from Researcher 1's (3.13.3 vs 3.14.6). The scientific pins match.
3. **Wolfram 14.2 is not activated.** All Wolfram work in F0 ran on 13.0.1.
4. **Mathematica start-value convention.** `EstimatedProcess` does not document its start value, so cross-checks use the explicit likelihood.
5. **Wide parameter uncertainty** at fold-size samples, and fold 1 has no crash data. Parameter stability is descriptive only.
6. **Choice of target mapping.** The primary sqrt(E Σr²) mapping sits above expected realised volatility by roughly the Jensen gap, which biases RMSE and MAE upward. QLIKE on variance is unaffected. The choice is fixed in advance.
7. **Last five targets.** These depend on returns beyond the snapshot (an inherited limitation). One-day risk evaluation loses one origin.
8. **Unverified references.** Holm (1979) and Acerbi–Székely (2014) need a manual check.

## 17. Decisions needed before F1

- Approve or amend the protocol, especially:
  - the primary family (C1–C5, 60 tests)
  - the M/L estimation windows
  - the primary forecast mapping
  - the F3 selection rule
- The data checks have passed (§3), so nothing data-related blocks F1.
- Approve F1 (stylized facts) as the next milestone.

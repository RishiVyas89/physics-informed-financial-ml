# F1: stylized facts of S&P 500 daily returns (development sample)

Researcher 2, finance stream. Prepared 2026-12-12 on `research/financial-econometrics`. This milestone is **descriptive only**: there is no forecasting, no model fitted for forecast comparison and no outer-fold scoring. [f_protocol.json](../../python/finance/f_protocol.json) has not been changed, and its review with Researcher 1 is still pending. Nothing in this report was used to choose models; the F2/F3 candidate set was fixed in F0.

## 1. Samples and labels

| Label | Sample | Use |
|---|---|---|
| **D: full-development descriptive** | all 2,990 sessions, positions 0–2989 (to the 2023-03-21 cutoff) | describing the data only. **It includes all four scoring blocks, so it must not inform model selection.** |
| **T1–T4: training-only** | protocol window M for each outer fold: positions 483 to 1976 / 2228 / 2485 / 2737 (1,494 / 1,746 / 2,003 / 2,255 returns) | the information available before each fold's scoring block |
| **Matched rows** | the 2,502 ML origins | analysis of the physics features; full-development unless marked "fold-1 training-only" |

The checksum is verified before any parsing. The original test period is not touched.

### No full-development result will be used for model selection

No full-development (D) result in this report is used to choose, rank, tune or exclude any model, distribution or feature in F2 or F3. Model choice there is already fixed by the protocol, which was written in F0 before any real data was analysed:

- the candidate set (A1–A5 and the reference models) is fixed in `f_protocol.json`, with `no_post_hoc_expansion: true`;
- per outer fold, the selected model is the candidate with the lowest **inner-validation** QLIKE, computed on that fold's training data only;
- AIC/BIC are reported only as diagnostics.

F1 changes none of this, and `f_protocol.json` was not edited. Training-only results (T1–T4) are reported for context only and are not used for selection either. If a later change to the protocol is ever proposed, it will be justified from training-only evidence and agreed with Researcher 1 before any scoring.

## 2. Methods and dependence-aware inference

- **Moving-block bootstrap** (2,000 replicates, fixed seeds) for moments, leverage correlations and asymmetry ratios, with block lengths of 20, 60 and 120 sessions.
- For rolling-window physics features, block lengths of 63, 126 and **252** sessions (1,000 replicates). These features are computed on overlapping 252- and 504-session windows: their lag-1 autocorrelation is 0.97–0.999, and the effective sample size is roughly n/window, about 5–10 independent windows. Intervals at block length 252 are the ones to read, and even they may be too narrow.
- **Newey–West HAC** (20 lags) for the mean.
- **ARCH-robust** standard errors for the autocorrelations of signed returns, se_k = sqrt(Σ x_t² x_{t−k}²) / Σ x_t². They feed a robust portmanteau statistic in the spirit of Lobato, Nankervis and Savin (2001), though not their exact statistic. Standard Ljung–Box tests are also reported, but for signed returns they over-reject under ARCH effects.
- The Normal and Student-t fits are i.i.d. maximum-likelihood summaries of the unconditional distribution. They ignore volatility clustering and are not forecasting models.
- Python ([f1_stylized_facts.py](../../python/finance/f1_stylized_facts.py)) computes all the inference.
- Mathematica 13.0.1 ([F1_stylized_facts.wl](../../mathematica/finance/F1_stylized_facts.wl)) recomputes every point estimate independently and draws all the figures. **All 28 Mathematica-vs-Python comparisons agree** ([compare_f1.py](../../python/finance/compare_f1.py), `f1_crosscheck.json`):
  - moments, ACFs, robust standard errors, Hill estimates, DFA, leverage and news-impact values: within 10⁻¹⁵
  - Student-t MLE: within 6×10⁻⁵ relative (optimiser tolerance)
  - Spearman correlations: exact for untied features; within 2.2×10⁻⁵ for the 8 permutation-entropy features, which have 261–1,106 tied values each and where Mathematica's `SpearmanRho` handles ties differently from scipy's average ranks
- Confidence intervals and synthetic contrasts in the figures come from the Python JSON and are labelled as such.

## 3. Return distribution (figures f1_1, f1_2, f1_6)

| | D (full development) | 95% block CI (block 60) |
|---|---|---|
| n | 2,990 | |
| mean (daily) | 3.6×10⁻⁴ (≈ 9.1% a year) | [1×10⁻⁴, 7×10⁻⁴]; HAC t = 2.00, p = 0.045 |
| standard deviation | 0.01132 (≈ 18.0% a year) | [0.0091, 0.0140] |
| skewness | −0.76 | [−1.26, −0.16] |
| excess kurtosis | 13.9 | [2.7, 20.8] |
| min / max | −0.128 / +0.090 | |
| fraction with \|z\| > 3 | 1.44% (Normal: 0.27%) | |
| fraction with \|z\| > 4 | 0.70% (Normal: 0.006%) | |
| Student-t ν (i.i.d. ML) | 2.59 | AIC favours t over Normal by 944 |
| Hill tail index, k = 60 | left 2.84, right 3.06 | |

- **Heavy tails are clear.** The QQ plots bend sharply away from the Normal line in both tails, while the Student-t follows the body and most of the tails (f1_2). Hill estimates range between about 1.9 and 3.7 for k from 10 to 300 (f1_6), so tails have a finite variance but quite possibly an infinite fourth moment, which fits a ν near 2.6. Excess kurtosis is therefore a poorly behaved statistic here, and its very wide interval reflects that.
- **Negative skew**: the block-bootstrap interval excludes zero at blocks 60 and 120 ([−1.26, −0.16] and [−1.19, −0.21]) but not at block 20 ([−1.37, +0.08]). The skew rests on a handful of crash days.
- **Caveat on ν and kurtosis.** A Student-t distribution has a finite k-th moment only when ν > k. With ν ≈ 2.6 < 4, the fitted distribution has an **infinite population kurtosis** (and, since ν < 3, no finite skewness either). The Hill estimates of about 2.8–3.1 point the same way. When the fourth moment does not exist, sample excess kurtosis does not converge to anything as n grows. It is driven by the few largest returns in the sample, and it jumps when one more extreme day enters the window (3.6 in T1 to 14.8 in T2). So the kurtosis figures in this report are descriptive of this sample only. They are not estimates of a population parameter, and their bootstrap intervals are not reliable coverage statements.
- **This ν is not comparable to GARCH-t's ν.** The ν here is fitted to *unconditional* returns as if they were i.i.d. The ν in a GARCH-t model describes the *conditional* innovations z_t = r_t/σ_t after time-varying volatility has been removed. A mixture of distributions with different variances is more heavy-tailed than any one of its components, so volatility clustering alone makes unconditional tails heavier. The conditional ν estimated in F3 is therefore expected to be larger, and the two numbers should not be compared or used to judge each other. Conversely, a GARCH process can have infinite unconditional kurtosis even when its innovations have finite kurtosis.

**Training-only windows** (training-only; the M windows are nested and expanding):

| | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| n | 1,494 | 1,746 | 2,003 | 2,255 |
| standard deviation | 0.0082 | 0.0092 | 0.0109 | 0.0108 |
| skewness | −0.47 | −1.52 | −1.05 | −0.99 |
| excess kurtosis | 3.6 | 14.8 | 22.0 | 20.8 |
| Student-t ν | 2.93 | 2.62 | 2.38 | 2.52 |
| Hill left / right | 4.39 / 3.78 | 2.66 / 3.10 | 2.69 / 2.34 | 2.85 / 2.51 |

**Fold 1's training data contains no crash and is much less heavy-tailed.** T2 onwards include the February–March 2020 sessions. This is a structural feature of the evaluation design, already noted in F0, and it means distributional parameters will differ substantially across folds.

## 4. Stationarity (descriptive; full-development sample)

| Series | ADF (H₀: unit root) | KPSS (H₀: stationary) | Reading |
|---|---|---|---|
| r (constant) | −12.0, p < 10⁻²¹ | 0.032, p ≥ 0.10 (table bound) | Both point to stationarity in levels |
| \|r\| (constant) | −8.2, p < 10⁻¹² | 0.74, p ≤ 0.01 (table bound) | No unit root, yet stationarity rejected: typical of very persistent or long-memory volatility, or of breaks in the volatility level |
| log Close (constant + trend) | −2.93, p = 0.15 | 0.28, p ≤ 0.01 (table bound) | Unit-root behaviour in the price level |

- The two tests have opposite null hypotheses, so they need to be read together.
- Both assume a stable data-generating process. With 2020 inside the sample, "stationary" here means only that returns do not wander like the price level does. It is not evidence of a constant distribution.
- KPSS p-values are interpolated from a table and capped at 0.01 and 0.10. The capped values are flagged in the JSON.

## 5. Temporal dependence (figure f1_3)

**Signed returns.**
- Small but non-zero autocorrelations: ρ₁ = −0.133, ρ₂ = +0.090.
- With ARCH-robust bands, ρ₁ lies just outside the band and most other lags inside.
- The standard Ljung–Box Q(10) is 211 (p ≈ 10⁻⁴⁰). This overstates the evidence, because the test's i.i.d. null is false under volatility clustering. The robust portmanteau gives p = 0.058 at 5 lags and p = 3×10⁻⁴ at 10 lags.
- **The robust evidence comes from the 2020 period.** On the training-only windows, the robust Q(10) is not significant for T1 (p = 0.74) or T2 (p = 0.83), and is significant for T3 (p = 7×10⁻⁵) and T4 (p = 8×10⁻⁵). This supports the zero-mean, no-ARMA design in the protocol and documents an episode of short-term mean reversion around the 2020 crash.

**Absolute and squared returns.**
- Strong and slowly decaying: the ACF of \|r\| is 0.36 at lag 1, 0.30 at lag 10, 0.063 at lag 50 and 0.023 at lag 100. For r² it is 0.47, …, 0.002 at lag 50.
- Shuffled \|r\| gives 95th percentiles of about 0.034 at every lag, so \|r\| stays above that level out to roughly lag 70–80.
- Ljung–Box on \|r\| and r² gives p ≈ 0 at every lag tested.
- ARCH-LM gives LM = 1,054 at 5 lags, 1,130 at 10 and 1,162 at 22 (all p < 10⁻²²⁰).
- Every training-only window shows strong ARCH effects as well (ARCH-LM at 5 lags: 187, 854, 788, 881).

**Volatility clustering is the dominant feature of the data**, which justifies modelling conditional variance at all.

## 6. Asymmetry and the leverage effect (figure f1_5)

**Leverage correlations.** corr(r_t, r²_{t+k}) is negative at almost every lag from 1 to 20:
- −0.074 at lag 1 and −0.176 at lag 2.
- Averaged over lags 1–5: −0.110, block CI [−0.150, −0.050] at block 60.
- The lag-1 CI excludes zero ([−0.142, −0.032]); the lag-5 CI does not ([−0.139, +0.018]).

The reverse direction, corr(r²_t, r_{t+k}) (does volatility predict returns?), is small and changes sign. The relationship runs from returns to later volatility.

**News impact** (full-development; uses next-5-session realised variance, positions 0–2984 only):
- Mean RV5² after the most negative decile of r_t is 18.2×10⁻⁴, against 11.6×10⁻⁴ after the most positive decile and 2.9–3.8×10⁻⁴ in the middle deciles.
- The response is asymmetric and V-shaped, not symmetric.
- After large moves (\|r_t\| above its median), RV5² following negative days is **1.66 times** that following positive days (661 negative vs 831 positive days). The 95% CI is [1.344, 2.016] with block length 20 and [1.344, 2.024] with block length 60.

**How that CI was computed.** It is a percentile interval from a non-circular moving-block bootstrap: 2,000 replicates, seed 20261269 + block length. Each resampling unit is a row (r_t, RV5²_{t+1..t+5}, large-move flag) for t = 0…2984, and whole blocks of 20 or 60 *consecutive* rows are drawn with replacement. The ratio is recomputed on each resampled series. The median threshold for "large" is fixed at its full-sample value.

**Overlap.** Consecutive RV5 targets share 4 of their 5 squared returns, so they are serially correlated by construction, on top of volatility clustering. Resampling single days would ignore this and give an interval that is too narrow. Here the overlap reaches only 4 sessions, much shorter than either block length. So within a block all overlapping pairs are kept intact, and the only overlap broken is at the joins between blocks: about 4 of every 20 rows at block 20, and 4 of every 60 at block 60. The interval is the same at both block lengths, so it is not sensitive to the choice. It is still an approximate interval, not an exact one.

Training-only: corr(r_t, r²_{t+1}) is −0.19, −0.21, −0.08 and −0.08 for T1–T4, the same sign in every window.

These descriptive results motivate the GJR and EGARCH candidates, which were already in the protocol. They do not by themselves show that an asymmetric model forecasts better.

## 7. Long memory vs finite memory (figure f1_4)

- **DFA of \|r\|** (project DFA, the same window grid as the Hurst features): **H = 0.924**. Shuffled \|r\| gives H with 5–95% range [0.45, 0.55] over 200 shuffles, so the persistence is a property of the time ordering.
- The ACF of \|r\| has a log–log slope of −0.91 over lags 1–100. This is a rough description; a power-law fit over 100 lags is not evidence of a power law.
- **Synthetic contrast.** GARCH(1,1) with Gaussian innovations and n = 2,990, using illustrative literature-typical parameters (*not estimated* from these data), 200 paths each:

| α+β | DFA H of \|r\| (mean, 5–95%) | ACF of \|r\| at lags 10 / 50 / 100 (mean) |
|---|---|---|
| 0.98 (α 0.08, β 0.90) | 0.82 [0.73, 0.92] | 0.126 / 0.049 / 0.014 |
| 0.99 (α 0.06, β 0.93) | 0.83 [0.73, 0.93] | 0.129 / 0.077 / 0.040 |
| S&P 500 (D) | **0.92** | 0.297 / 0.063 / 0.023 |

**What this means:**
1. A short-memory GARCH process, whose autocorrelations decay exponentially, routinely produces DFA H of \|r\| between 0.73 and 0.93 in samples this long. **A high Hurst exponent of \|r\| is therefore not, by itself, evidence of long-range dependence.** The observed 0.92 sits at the top of the GARCH range, not outside it.
2. The observed ACF at lags 50–100 lies within the GARCH bands. The excess appears at short lags (0.30 vs 0.13 at lag 10), a pattern heavy-tailed or asymmetric innovations could also produce.
3. On single windows of 252 and 504 sessions, synthetic GARCH gives a mean H of 0.58–0.63 (252) and 0.65–0.70 (504). The project's rolling features average **0.78 and 0.83**. So the real \|r\| windows are more persistent than this simple GARCH, but the gap is not a test of long memory. Heavy tails, regime shifts and the 2020 episode can all raise windowed H.
4. **α+β is not a Hurst exponent.** F4 should treat \|r\|-Hurst as a persistence descriptor that may carry information beyond GARCH, not as a physical long-memory parameter.

Training-only DFA H of \|r\|: 0.78, 0.79, 0.90 and 0.95 for T1–T4. The estimate rises as 2020 enters the window, which again points to an episode rather than a stable long-memory exponent.

## 8. Physics features and volatility (figures f1_7, f1_8)

These are full-development descriptive results on the 2,502 matched rows. The tercile edges use all matched rows (RV22 = 0.0288 and 0.0471) and are **not** training-only. Spearman correlations with block-252 95% intervals:

| Feature | ρ with trailing RV22 | ρ with next-5-session RV | Fold-1 training-only (RV22 / RV5) |
|---|---|---|---|
| hurst_abs_r_252 | +0.17 [−0.07, +0.47] | +0.14 [−0.01, +0.36] | +0.14 / +0.12 |
| hurst_abs_r_504 | +0.02 [−0.21, +0.31] | +0.02 [−0.16, +0.22] | −0.08 / −0.05 |
| hurst_r_504 | −0.20 [−0.51, +0.12] | −0.16 [−0.39, +0.07] | −0.51 / −0.36 |
| pe_abs_r_252_m3 | −0.39 [−0.57, −0.07] | −0.30 [−0.47, −0.01] | −0.08 / −0.02 |
| pe_abs_r_252_m4 | −0.33 [−0.53, −0.03] | −0.25 [−0.43, −0.00] | −0.01 / −0.00 |
| diff_centered_252 | +0.24 [−0.06, +0.45] | +0.19 [−0.06, +0.36] | +0.07 / +0.02 |

The full table of all 16 features is in `f1_python.json` and figure f1_7.

- **Hurst of \|r\| (252 sessions)** rises with the volatility tercile: 0.73, 0.79, 0.82. In the low tercile the block-252 interval is [0.67, 0.81]; in the high tercile [0.74, 0.98]. These overlap, so the volatility-clustering descriptor is higher in turbulent periods, but the evidence is weak once overlapping windows are accounted for. The 504-session version shows no monotone pattern.
- **Entropy of \|r\|.** Permutation entropy of \|r\| is lower in high-volatility periods: 0.9967, then 0.9959, then 0.9907 for the 252-session, order-3 feature. Its correlation interval with RV22 excludes zero even at block 252. Read physically, turbulent periods have more ordinal structure in the magnitude of returns. **However, the fold-1 training-only correlation is only −0.08.** The full-development relationship comes mostly from later periods, including 2020, so it should not be assumed to hold out of sample.
- **Diffusion.** The centred diffusion exponent rises mildly with volatility (0.863 → 0.895). The raw exponent falls (0.934 → 0.913). Both intervals include zero.
- **Signed-return Hurst and entropy** have mostly negative but imprecise correlations with volatility. The strongest, hurst_r_504 in fold 1 (−0.51), has a full-development interval that includes zero.
- **Overall:** apart from the entropy of \|r\|, no physics–volatility relationship survives dependence-aware intervals on the full development sample, and none is stable between fold-1 training data and the full sample. This fits Researcher 1's finding that physics augmentation sometimes helps numerically without statistical significance. **For F4:** these full-development correlations must not be used to choose which physics features enter a GARCH-X model. They include the scoring blocks. Feature choice for F4 will be fixed in its own design review, either specified in advance on physical grounds or selected on training-only data inside each fold.

## 9. Figures

All figures are in `results/figures/finance/` (PDF and PNG). They show aggregate quantities only; no time-series figure of prices or returns was produced.

| File | Content |
|---|---|
| f1_1_return_distribution | histogram with Normal and Student-t fits, linear and log density |
| f1_2_qq_normal_student_t | QQ plots against the fitted Normal and Student-t |
| f1_3_autocorrelation | ACF of r, \|r\| and r² with i.i.d. and ARCH-robust bands |
| f1_4_memory_acf_dfa | log–log ACF of \|r\| against synthetic GARCH bands; DFA of \|r\| against shuffled data |
| f1_5_leverage_news_impact | leverage correlations with block CIs; news impact by return decile |
| f1_6_hill_tail_index | Hill plots for losses and gains |
| f1_7_physics_spearman | Spearman correlations of the 16 physics features with block-252 CIs |
| f1_8_physics_by_volatility_tercile | means of 9 physics features by volatility tercile, with block-252 CIs |

**Disclosure note:** the histogram, QQ plots, log-density panel and Hill plots are functions of the empirical return distribution. The most extreme individual daily returns can be read off them, though without dates. This is standard for stylized-facts figures and is consistent with the existing tracked EDA figures. The QQ-plot PDF is exported as a raster image so that it does not embed every sorted return as an exact vector coordinate. Flag it if Researcher 1's data terms require otherwise.

## 10. Execution and reproducibility

```powershell
.\.venv-finance\Scripts\python.exe python/finance/f1_stylized_facts.py      # about 3.5 min
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F1_stylized_facts.wl   # about 1 min
.\.venv-finance\Scripts\python.exe python/finance/compare_f1.py
```

- Seeds: 20261212 (+ offsets) for bootstraps and simulations; Mathematica's shuffle seed is 20261212.
- Inputs: the approved snapshot (SHA-256 `7b85f7ac…c37c29`) and the existing DFA implementation `python/hurst_dfa.py`.
- Outputs: `f1_python.json`, `f1_mathematica.json`, `f1_crosscheck.json`. All are aggregate, with no dates or per-observation values.

## 11. Limitations

- Full-development results include the scoring periods. They describe the data and were not used for, and must not be used for, model or feature selection.
- Block-bootstrap intervals for rolling-window features rest on about 5–10 effective windows and may still be too narrow. The tercile and correlation summaries are descriptive, not hypothesis tests. No multiple-testing correction is applied, and none of these results is confirmatory.
- Excess-kurtosis intervals are unreliable when the fourth moment may not exist.
- The synthetic GARCH contrast uses illustrative parameters and Gaussian innovations. It shows that the inference is possible, not what the best-fitting process is.
- The last five RV5 targets depend on returns outside the snapshot, so the news-impact analysis stops at position 2984.
- Stationarity tests assume a stable process, and the 2020 episode violates that.

## 12. References added in F1 (verified through Crossref, 2026-12-12)

- Hill, B. M. (1975). A simple general approach to inference about the tail of a distribution. *Annals of Statistics* 3(5), 1163–1174. doi:10.1214/aos/1176343247
- Christie, A. A. (1982). The stochastic behavior of common stock variances: value, leverage and interest rate effects. *Journal of Financial Economics* 10(4), 407–432. doi:10.1016/0304-405X(82)90018-6
- Bouchaud, J.-P., Matacz, A. and Potters, M. (2001). Leverage effect in financial markets: the retarded volatility model. *Physical Review Letters* 87(22), 228701. doi:10.1103/PhysRevLett.87.228701
- Lobato, I., Nankervis, J. C. and Savin, N. E. (2001). Testing for autocorrelation using a modified Box–Pierce Q test. *International Economic Review* 42(1), 187–205. doi:10.1111/1468-2354.00106

Also used from the F0 list: Cont (2001); Mandelbrot (1963); Engle (1982, ARCH-LM); Ljung and Box (1978); Dickey and Fuller (1979); Kwiatkowski et al. (1992); Newey and West (1987); Künsch (1989); Ding, Granger and Engle (1993); Peng et al. (1994); Liu et al. (1999); Bandt and Pompe (2002).

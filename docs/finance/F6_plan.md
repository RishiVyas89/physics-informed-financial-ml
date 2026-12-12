# F6 plan: regime and stress analysis (descriptive)

Researcher 2, finance stream, 12 Dec 2026. Written and committed **before any F6 result is computed**. It follows protocol v1.0 `regimes_F6_outline` and Researcher 1's instruction after the F4 approval.

## 1. Scope and status

- **All F6 results are descriptive.** There is **no new confirmatory test family**, no Holm correction, and nothing in F6 changes an F2–F5 conclusion. Any p-value shown is unadjusted and labelled exploratory.
- **No refitting.** F6 reads only existing outputs:
  - F2–F4 forecasts (private `f2_forecasts.csv`, `f3_forecasts.csv`, `f4_forecasts.csv`);
  - F5 VaR/ES (private `f5_forecasts.csv`);
  - the archived parameter estimates in `f2_results.json`, `f3_results.json` and `f4_results.json`;
  - the Ridge E0 and MLP D1 references;
  - the checksummed development snapshot, for regime inputs and physics feature values.
- **Data scope:** development snapshot only, ending 2023-03-21. The original test period is not accessed. D0–D6 results are read-only. Dated per-origin output stays in `results/tables/finance/private/`.

## 2. Regime definitions (reused from the ML stream, D4/D6-C; not re-derived)

Two kinds of regime are kept strictly separate in every table and sentence:

| Kind | Definition | Known at the forecast origin? |
|---|---|---|
| **Observable: low / medium / high** | Per fold, the terciles of `RV22_past` over the outer training rows, after dropping the first 19 training origins (the D4 eligibility rule). The lower and middle groups include their upper boundaries. A scoring origin is classified by its own trailing `RV22_past` (sessions t−21 .. t). | **yes** |
| **Retrospective extreme** | Per fold, the scoring origins whose realised 5-session target is ≥ the 95th percentile of the outer-training target (same trimmed training rows) | **no**: it uses the subsequently realised volatility; it is a stress subset for description only, never a signal |

**Implementation.** The same index arithmetic as `python/deep_learning/robustness_d6c.load_inputs`, applied to the audited folds.

**Verification before any F6 statistic is computed.** The private D4/D5 per-origin archives are not available in this checkout, so membership is verified against the tracked aggregates:
1. The four folds' thresholds equal `results/tables/robustness/regime_thresholds.csv` (tolerance 10⁻¹⁵).
2. The counts are **129 / 224 / 655** (low / medium / high) and **140** extreme origins.
3. Ridge E0's and the MLP D1 ensemble's per-regime n, RMSE, MAE, QLIKE and severe-under-prediction count reproduce their rows in `results/tables/robustness/regimes.csv` (relative tolerance 10⁻¹²).

If any check fails, F6 stops and reports the failure.

## 3. Analyses

| # | Analysis | Models | Statistics |
|---|---|---|---|
| A | **Forecast performance by regime** (low, medium, high; extreme vs other) | F2 (B1, B2, B2b, B3, B4), F3 (A1–A5 and F3 selected), F4 (GX-H, GX-PE, GX-D, GX-RV, GX-ALL), Ridge E0, MLP D1; all on the M window with the primary mapping | n, RMSE, MAE, QLIKE, mean forecast ÷ mean target, under-prediction frequency. Per regime, the rank and the difference from B4. |
| B | **Severe under-prediction** | as A | The count and share of forecasts below half the realised value (the D5/D6-C definition), by regime, with how many fall in the extreme subset. Also the 95th percentile of the under-prediction magnitude and the share of squared loss in the worst 5% of origins. |
| C | **VaR exceedances by regime** | the F5 models: HS500, EWMA94, B4, A1, F3 selected; 95% and 99% | Exceedance count, rate and expected count by observable regime (at the origin) and by retrospective extreme. Also the mean loss beyond VaR on exceedance days. No Kupiec or Christoffersen test per regime. |
| D | **Persistence and negative-shock response across folds** | archived M-window fits of B4, A1–A5 and the F4 GX arms | α + β (or β for EGARCH), half-life, and the unconditional variance. For GJR and EGARCH, the news-impact asymmetry: the ratio of next-session variance after a −2σ shock to that after a +2σ shock, at the fold's unconditional variance. Robust standard errors are shown where archived. |
| E | **Physics features in turbulent periods** | the three F4 features (`hurst_abs_r_252`, `pe_abs_r_252_m3`, `diff_centered_252`), with all 16 in a supplementary table | Each feature's origin-time value (the F4 §3.2 convention: window ending at r_t), standardised with each fold's training moments; mean and quartiles by observable regime and by extreme vs other; Spearman correlation with RV22_past. Also the F4 intercept multiplier e^{δ̂z} by regime, i.e. how much each GX model shifted its baseline variance in turbulent periods. |

## 4. Conventions fixed now

- **Severe under-prediction:** forecast < 0.5 × realised RV5. **QLIKE floor:** 10⁻⁶, as in F2.
- **VaR regimes:** the origin's regime applies to that origin's one-day VaR. The 1,007 F5 origins are the F2 origins without position 2989.
- **News-impact ratio:**
  - GJR: (ω + (α + γ)·4h̄ + βh̄) / (ω + α·4h̄ + βh̄), with h̄ the model's unconditional variance;
  - EGARCH: exp(γ·(−2) − γ·(+2)) = e^{−4γ}, the log-variance asymmetry in arch's parameterisation.
- **Clustering caveat:** consecutive 5-session targets overlap, so extreme origins come in clusters rather than as independent events. Regime cells are small: 129 low origins, and fold 2 has none in the low regime.

## 5. Outputs

- **Committed (aggregate only):**
  - `python/finance/run_f6.py`
  - `results/tables/finance/f6_results.json`
  - `docs/finance/F6_results_report.md`
- **Private (git-ignored):** `results/tables/finance/private/f6_origin_regimes.csv` (dated regime labels per origin).

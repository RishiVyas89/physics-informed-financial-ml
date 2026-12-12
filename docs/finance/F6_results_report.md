# F6: regime and stress analysis (descriptive)

Researcher 2, finance stream. Run 2026-12-12 under [F6_plan.md](F6_plan.md), which was committed (dd31cc7) before any F6 result was computed.

**Scope.**
- **Everything here is descriptive.** There is no test family, no Holm correction and no p-value, and no F2–F5 conclusion changes.
- **No model was refitted.** F6 reads the existing F2–F5 forecasts and the archived parameter estimates.
- **Two kinds of regime are reported separately throughout:**
  - **observable regimes** (low / medium / high), known at the forecast origin;
  - the **retrospective extreme** subset, defined by volatility realised *after* the origin. It describes stress periods and can never be used as a forecasting signal.

## 1. Regime definitions and verification

The definitions are reused from the ML stream (D4/D6-C):

| Regime kind | Rule |
|---|---|
| Observable | Per fold, the terciles of trailing 22-session RV over the outer training rows, after dropping the first 19 (the D4 eligibility rule). Each origin is classified by its own trailing RV22. |
| Retrospective extreme | Per fold, the origins whose realised 5-session target is ≥ the 95th percentile of the outer-training target. |

**Verification passed before any statistic was computed.** The private D4/D5 per-origin archives are not in this checkout, so membership was checked against the tracked aggregates instead:
- the thresholds equal `results/tables/robustness/regime_thresholds.csv` (to 7.6×10⁻¹⁷);
- the counts are **129 low / 224 medium / 655 high** and **140 extreme**;
- Ridge E0's and the MLP D1 ensemble's per-regime n, RMSE, MAE, QLIKE and severe-under-prediction counts reproduce `results/tables/robustness/regimes.csv` (to 1.5×10⁻¹⁴).

**What this verification covers (clarified after Researcher 1's 20:22 IST review).** This is an aggregate-based verification. The thresholds, counts and per-regime statistics match the archived aggregates, so a membership error would have to leave all of them unchanged. It is not an independent per-origin membership check: the private D4/D5 per-origin regime labels were not compared origin by origin. That check needs those archives and is listed in [F7_plan.md](F7_plan.md).

**Regime counts by fold:**

| Fold | low | medium | high | extreme |
|---|---|---|---|---|
| 1 | 84 | 77 | 91 | 29 |
| 2 | 0 | 47 | 205 | 63 |
| 3 | 45 | 100 | 107 | 1 |
| 4 | 0 | 0 | 252 | 47 |

**Regimes are partly confounded with folds:**
- fold 4 is entirely "high";
- fold 2 has no "low" origins;
- 110 of the 140 extreme origins fall in folds 2 and 4.

The extreme origins also come in clusters, because consecutive 5-session targets overlap.

## 2. Forecast performance by regime (primary mapping, M window)

QLIKE, with each model's rank among 18 in brackets, then MAE. Lower is better.

| Model | low (129) | medium (224) | high (655) | extreme (140, retrospective) | other (868) |
|---|---|---|---|---|---|
| B4 GARCH(1,1) | 0.540 [8] · 0.00579 | 0.631 [5] · 0.00675 | 0.416 [6] · 0.01002 | 1.490 [7] · 0.02347 | 0.317 [4] · 0.00638 |
| A1 GARCH-t | 0.572 [10] · 0.00569 | 0.628 [4] · 0.00692 | 0.391 [2] · 0.01072 | 1.264 [3] · 0.02304 | 0.339 [9] · 0.00701 |
| A3 GJR-t | 0.511 [5] · 0.00534 | 0.867 [14] · 0.00708 | 0.473 [11] · 0.01064 | 1.970 [11] · **0.02167** | 0.338 [8] · 0.00715 |
| A4 EGARCH-N | **0.478 [1]** · 0.00536 | 1.010 [15] · 0.00674 | 0.581 [16] · 0.01028 | 2.935 [16] · 0.02667 | **0.297 [1]** · 0.00599 |
| F3 selected | 0.538 [7] · 0.00538 | 0.838 [13] · 0.00677 | 0.505 [13] · 0.01052 | 2.211 [13] · 0.02517 | 0.321 [7] · 0.00642 |
| GX-H | 0.602 [12] · 0.00625 | **0.529 [1]** · 0.00694 | 0.413 [4] · 0.01036 | 1.215 [2] · 0.02306 | 0.342 [10] · 0.00682 |
| GX-PE | 0.481 [2] · 0.00600 | 0.653 [9] · 0.00731 | 0.400 [3] · 0.01022 | 1.373 [5] · 0.02278 | 0.321 [6] · 0.00681 |
| GX-D | 0.632 [14] · 0.00612 | 0.618 [3] · 0.00682 | 0.414 [5] · 0.01014 | 1.362 [4] · 0.02311 | 0.346 [11] · 0.00659 |
| GX-RV | 0.538 [6] · 0.00578 | 0.647 [7] · 0.00666 | 0.421 [7] · 0.01019 | 1.521 [8] · 0.02365 | 0.319 [5] · 0.00645 |
| GX-ALL | 0.585 [11] · 0.00621 | 0.539 [2] · 0.00719 | **0.387 [1]** · 0.01044 | **1.046 [1]** · 0.02197 | 0.349 [13] · 0.00712 |
| EWMA 0.94 | 0.702 [16] · 0.00557 | 0.652 [8] · 0.00745 | 0.457 [9] · 0.01259 | 1.450 [6] · 0.02735 | 0.384 [17] · 0.00783 |
| Ridge E0 | 0.668 [15] · 0.00500 | 1.502 [18] · 0.00644 | 0.647 [17] · **0.00965** | 3.782 [17] · 0.02508 | 0.365 [14] · **0.00564** |
| MLP D1 | 0.611 [13] · **0.00482** | 1.048 [16] · **0.00627** | 0.527 [14] · 0.01095 | 2.560 [14] · 0.02937 | 0.346 [12] · 0.00586 |

All 18 models, with RMSE, the forecast-to-target ratio and ranks, are in `f6_results.json`.

**Reading.**
- **Physics GARCH-X and GARCH-t gain in turbulent periods and lose in calm ones.**
  - In the high regime and the extreme subset, GX-ALL, A1 and GX-H/PE/D have lower QLIKE than B4.
  - In the "other" subset, all the GX arms and A1 have higher QLIKE than B4 (0.32–0.35 against 0.317), and they over-forecast more: mean forecast ÷ mean target is 1.14–1.21, against B4's 1.13.
  - This is the regime-level source of F4's "lower QLIKE, higher MAE" pattern.
- **The asymmetric models (GJR, EGARCH) do best in calm conditions** (low regime and "other") but badly in medium and high: A4's QLIKE is 2.9 in the extreme subset.
- **Every model under-predicts in the extreme subset.**
  - Mean forecast ÷ mean target ranges from 0.45 (ARCH(1)) to 0.83 (A3).
  - 73–98% of the forecasts are below the realised value.
  - GX-ALL has the lowest extreme RMSE and QLIKE; A3 has the lowest extreme MAE.
- **The ML references have the lowest MAE in every observable regime and in "other", but among the worst QLIKE in medium, high and extreme**, where they systematically under-forecast (ratio 0.87–0.95 in high).

## 3. Severe under-prediction (forecast < ½ × realised)

| Model | total | in extreme subset | low / medium / high |
|---|---|---|---|
| B4 GARCH(1,1) | 49 | 42 | 10 / 10 / 29 |
| A1 GARCH-t | 40 | 34 | 10 / 10 / 20 |
| A3 GJR-t | 39 | 28 | 7 / 12 / 20 |
| F3 selected | 49 | 38 | 8 / 11 / 30 |
| GX-H | 45 | 38 | 10 / 8 / 27 |
| GX-PE | 41 | 37 | 6 / 11 / 24 |
| GX-D | 46 | 37 | 6 / 13 / 27 |
| GX-RV | 51 | 42 | 9 / 13 / 29 |
| **GX-ALL** | **31** | 25 | 9 / 7 / 15 |
| EWMA 0.94 | 43 | 33 | 14 / 11 / 18 |
| ARCH(1) | 79 | 79 | 3 / 9 / 67 |
| Ridge E0 | 77 | 45 | 17 / 21 / 39 |
| MLP D1 | 76 | 44 | 15 / 21 / 40 |

- **For the GARCH family (including the GX arms), severe misses are almost all stress events.** 72–90% of them fall in the retrospective extreme subset, against 58% for Ridge and the MLP. The ML models have 32 severe misses each outside the retrospective extreme subset, against 7 for B4. Outside the extreme subset does not mean the observable calm regime: those origins can lie in any observable regime, including high (the regime split of all severe misses is in the last column).
- **GX-ALL has the fewest severe misses** (31; B4 has 49). The single-feature arms reduce them only slightly (41–46), and GX-RV does not reduce them at all (51).
- **Squared loss is concentrated.** The worst 5% of origins carry 61–71% of each model's squared loss.

## 4. VaR exceedances by regime (one-day VaR from F5; 1,007 origins)

Each cell gives exceedances against the expected count. The regime is the origin's.

| Model, level | low | medium | high | extreme (retrospective) | other |
|---|---|---|---|---|---|
| HS500, 95% | 3 / 6.5 | 5 / 11.2 | 45 / 32.7 | 39 / 7.0 | 14 / 43.4 |
| EWMA, 95% | 11 / 6.5 | 11 / 11.2 | 38 / 32.7 | 28 / 7.0 | 32 / 43.4 |
| B4, 95% | 9 / 6.5 | 11 / 11.2 | **51 / 32.7** | 32 / 7.0 | 39 / 43.4 |
| A1, 95% | 11 / 6.5 | 12 / 11.2 | **52 / 32.7** | 32 / 7.0 | 43 / 43.4 |
| F3 selected, 95% | 13 / 6.5 | 15 / 11.2 | 54 / 32.7 | 32 / 7.0 | 50 / 43.4 |
| HS500, 99% | 0 / 1.3 | 0 / 2.2 | 16 / 6.5 | 16 / 1.4 | 0 / 8.7 |
| EWMA, 99% | 6 / 1.3 | 8 / 2.2 | 15 / 6.5 | 17 / 1.4 | 12 / 8.7 |
| B4, 99% | 7 / 1.3 | 8 / 2.2 | 19 / 6.5 | 17 / 1.4 | 17 / 8.7 |
| A1, 99% | 5 / 1.3 | 4 / 2.2 | 8 / 6.5 | 9 / 1.4 | 8 / 8.7 |
| F3 selected, 99% | 5 / 1.3 | 4 / 2.2 | 12 / 6.5 | 11 / 1.4 | 10 / 8.7 |

**Reading.**
- **At 95%, the GARCH models' excess exceedances (F5) occur in the high regime** (51–54 against 32.7). In low and medium they are close to nominal.
- **HS500 shows the classic pattern:**
  - **95%:** it under-covers in high (45 against 32.7) and over-covers in low and medium (8 against 17.7). Its aggregate coverage looks correct only because these errors cancel.
  - **99%:** all 16 of its exceedances fall in the high regime, and in the extreme subset.
- **At 99%, Gaussian tails (B4, EWMA) fail in every regime.** B4 has 7 against 1.3 in the low regime.
- **A1 GARCH-t's 99% excess comes mainly from calm regimes:** 9 against 3.5 expected in low plus medium, but 8 against 6.5 in high.
- **The extreme subset contains 4–6 times the expected exceedances at 95% for every model.** This is partly by construction: the subset is selected on realised 5-session volatility, which includes the next day's loss.

## 5. Persistence and negative-shock response across folds (archived M-window fits)

| Model | Persistence, folds 1 / 2 / 3 / 4 | Half-life (sessions) | News impact −2σ ÷ +2σ |
|---|---|---|---|
| B4 GARCH-N | 0.932 / 0.941 / 0.954 / 0.953 | 10–15 | 1 (symmetric) |
| A1 GARCH-t | 0.979 / 0.982 / 0.986 / 0.986 | 32–50 | 1 |
| A2 GJR-N | 0.949 / 0.956 / 0.969 / 0.965 | 13–22 | 2.45 / 2.79 / 2.07 / 2.10 |
| A3 GJR-t | 0.978 / 0.982 / 0.989 / 0.989 | 31–64 | 2.77 / 3.08 / 2.69 / 2.77 |
| A4 EGARCH-N (β) | 0.928 / 0.923 / 0.930 / 0.930 | 9–10 | 2.57 / 2.84 / 2.08 / 2.11 |
| A5 EGARCH-GED (β) | 0.933 / 0.927 / 0.944 / 0.943 | 9–12 | 2.65 / 2.94 / 2.22 / 2.26 |
| GX-H / PE / D | 0.927–0.950 | 9–14 | 1 |
| GX-RV | 0.954 / 0.963 / 0.967 / 0.967 | 15–21 | 1 |

**Reading.**
- **Persistence rises as the training window grows** (B4: 0.932 → 0.953), as the window absorbs the 2020 episode.
- **Student-t models are markedly more persistent** (half-life 32–64 sessions, against 10–15 for B4). Heavy tails let isolated large shocks count less, which leaves more weight on persistence.
- **Negative shocks dominate.** In both GJR models, α is essentially 0 in folds 1–2 (≤ 1.5×10⁻¹⁰), so the whole ARCH response comes from negative returns. In folds 3–4, α is small (0.01–0.08) next to γ (0.29–0.37). A −2σ shock raises next-session variance about 2–3 times as much as a +2σ shock, in GJR and EGARCH alike.
- **The asymmetry peaks in fold 2 and is lower in folds 3–4.**
- **The physics intercept leaves persistence near B4's.** GX-RV raises persistence instead: its negative δ makes the intercept counteract recent volatility.

## 6. Physics features in turbulent periods

Each feature is taken at the forecast origin (window ending at r_t, the F4 §3.2 convention) and standardised with each fold's training moments. `hurst_abs_r_252` and `pe_abs_r_252_m3` are computed from absolute returns. `diff_centered_252` is not: it is the centred MSD scaling exponent of the log-price path reconstructed from **signed** returns within each window. The table gives the mean z by regime and the Spearman correlation with trailing RV22.

| Feature | low | medium | high | extreme | other | ρ with RV22 |
|---|---|---|---|---|---|---|
| `hurst_abs_r_252` | +0.26 | +0.69 | +0.89 | **+1.25** | +0.69 | +0.16 |
| `pe_abs_r_252_m3` | −0.71 | −1.58 | **−2.45** | −2.01 | −2.04 | −0.44 |
| `diff_centered_252` | +0.24 | +0.12 | +0.64 | **+1.12** | +0.37 | +0.17 |

**F4 intercept multiplier e^{δ̂z} (mean):**

| Model | low | medium | high | extreme | other |
|---|---|---|---|---|---|
| GX-H | 1.10 | 1.25 | 1.30 | 1.41 | 1.24 |
| GX-PE | 1.34 | 1.35 | 1.74 | 1.45 | 1.63 |
| GX-D | 1.11 | 1.04 | 1.13 | 1.22 | 1.09 |
| GX-RV | 1.21 | 1.01 | 0.74 | 0.66 | 0.89 |

**Reading.**
- **Hurst of |r| and the signed-path diffusion exponent rise in turbulent periods.** Both are highest in the extreme subset (z ≈ +1.1 to +1.25). Their correlation with trailing RV22 is weak (ρ ≈ 0.16). A weak correlation shows they are not near-duplicates of RV22. It does not establish that they carry incremental predictive information; F4 found no such benefit after Holm.
  - GX-H's baseline variance is 41% higher on extreme origins (multiplier 1.41), against 24% higher elsewhere. That points the right way, but it is far too small to close the under-prediction gap of §2: mean forecast ÷ target is about 0.71.
- **The entropy of |r| has drifted far below its training range throughout the scoring period.** Its mean z is −2.0 even outside stress, and −2.45 in the high regime.
  - So GX-PE raises its intercept nearly everywhere (multiplier 1.3–1.7). This distribution shift relative to training is a plausible partial explanation of its over-forecasting in calm periods (§2), and suggests that much of GX-PE's behaviour reflects a level shift rather than a response to turbulence. It is not a demonstrated causal explanation; F6 does not isolate it.
  - The entropy multiplier is *lower* in the extreme subset than outside it (1.45 against 1.63).
- **GX-RV lowers its intercept when trailing RV is high** (0.74 in high, 0.66 in extreme). This offsets the GARCH terms and is consistent with δ̂ < 0 (F4).
- **Of all 16 features** (supplementary table in the JSON), the 504-session |r| entropies have the strongest negative association with RV22 (ρ ≈ −0.5). The 504-session Hurst and diffusion features are *negatively* related to RV22 (ρ ≈ −0.14 to −0.34), unlike their 252-session versions.

**Caveats.**
- These are slow, 252/504-session statistics, so the regime contrasts partly reflect fold-level shifts (§1).
- All of this is descriptive and says nothing causal about market mechanisms.

## 7. Summary

1. **Errors are concentrated in stress.** The worst 5% of origins carry 61–71% of squared loss. Every model under-predicts in the retrospective extreme subset, and 72–90% of the GARCH family's severe misses fall there.
2. **Regime trade-off.**
   - Heavy-tailed and physics GARCH-X models gain in high and extreme periods but lose in calm ones.
   - Asymmetric models (GJR/EGARCH) are best in calm conditions and poor in turbulent ones.
   - No model is best in every regime.
3. **VaR.** The GARCH family's 95% under-coverage comes from the high regime. HS500's apparently correct coverage hides compensating regime errors. GARCH-t's 99% excess comes mainly from calm regimes.
4. **Dynamics.** Persistence grows with the training window. Negative shocks raise variance about 2–3 times as much as positive shocks.
5. **Physics features.** Hurst of |r| and the signed-path diffusion exponent rise in turbulent periods, and the intercept shift they induce points the right way but is small. Weak correlation with RV22 does not establish incremental predictive information. Entropy of |r| sits far outside its training range throughout scoring, a plausible partial (not demonstrated causal) explanation of GX-PE's calm-period over-forecasting.

**Limitations.**
- Descriptive only.
- Regimes are confounded with folds.
- The extreme subset is retrospective and clustered.
- Low-regime cells are small (129 origins, from folds 1 and 3 only).
- The 99% cells have expected counts of 1–9.

## 8. Files

- **Committed (aggregate only):**
  - `python/finance/run_f6.py`
  - `results/tables/finance/f6_results.json`
  - `docs/finance/F6_plan.md`
  - this report
- **Private (git-ignored):** `results/tables/finance/private/f6_origin_regimes.csv`

Reproduce (requires the private F2–F5 outputs and the D1 forecasts):

```powershell
.\.venv-finance\Scripts\python.exe python/finance/run_f6.py
```

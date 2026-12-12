# F7 plan: joint descriptive synthesis of the finance stream and D0–D6 (for review before any computation)

Researcher 2. Written 12 Dec 2026, after Researcher 1 accepted F6 (20:22 IST). **No F7 number has been computed.** This plan is committed and reviewed before the F7 script is written or run. F7 is the final computational milestone of the finance stream.

## 0. Amendments after Researcher 1's review (12 Dec 2026, 21:41 IST; reviewed commit 8123f78)

The plan is approved in principle with these amendments, which are recorded here before any F7 computation:
1. Retain all **71 aligned ML configurations and 20 eligible finance configurations** for the 91-model joint leaderboard.
2. The representative panel has **22 members: 14 ML and 8 finance** (§3). The membership is unchanged; only the count is corrected.
3. **D5/P3 is the matched comparator** whenever P4's structural-regularisation benefit is discussed (§3).
4. **Regime-table coverage is verified**, and archived aggregates are distinguished from newly verified per-origin statistics in every table (§4, §7).
5. **Documented numerical tolerances** are used for cross-environment score reproduction (§7).
6. Every existing validation exception, mapping difference, feature-timing difference, original statistical family and the holdout exclusion is preserved (§6).

Researcher 1 supplied the private D2–D5 forecast archives (verified handoff; see [F7_integration_inventory.md](F7_integration_inventory.md)). The independent per-origin regime-membership verification is to be completed before F7 closes. If historical membership records are unavailable, reconstructed membership checks are reported separately from direct agreement with archived membership labels. No new training, refitting or inference is authorised.

## 1. Scope and constraints

- **Descriptive only.** There is no new hypothesis family, no new p-value, no Holm correction and no confirmatory claim. Archived p-values are quoted only inside their original families.
- **No new training, architectures, experiments or refits.** F7 reads the existing finance forecasts (F2–F5 ledgers) and the archived D0–D6 outputs.
- **No holdout access.** The original-test exclusion is preserved. Historical holdout aggregates, already committed, are quoted only as the ML stream reported them, and kept apart from the development population.
- **No retrospective protocol change.** Protocol v1.0, CL-1 to CL-17 and the F4 design v3 stay frozen.
- **Privacy.** Committed outputs are aggregates only: no dates and no per-origin values. Figures show aggregates only (pooled, by fold, by regime). There are no time-series plots of per-origin forecasts or targets.

## 2. Populations (unchanged definitions)

| Population | Definition | Used for |
|---|---|---|
| development-1008 | the 1,008 scoring origins, 4 folds × 252, TimeSeriesSplit(4, test 252, gap 5) | the five-day volatility leaderboard |
| Observable regimes | D4/D6-C RV22_past terciles on outer training rows after `iloc[19:]`: 129 / 224 / 655 | regime tables |
| Retrospective extreme | target ≥ 95th percentile of the outer-training target: 140 origins | stress description only, never a forecasting signal |
| One-day risk | 1,007 origins, loss −r_{t+1} | F5 VaR/ES, reported separately (§6) |

Other ML populations in `population_registry.csv` (historical/val, early Hurst, original holdout) are excluded from the joint leaderboard and listed only as context with their own labels.

## 3. Models

**ML stream: the complete 71-model aligned D6 registry** (`master_scores.csv`, `score_population == development-1008`, pooled rows):

| Phase | Configurations |
|---|---|
| Ridge (E0–E5) | 16 |
| XGBoost (fixed and tuned X1–X10) | 20 |
| D1 MLP | 1 |
| D2 physics MLP (tuned and controlled M1–M10) | 18 |
| D3 recurrence (LSTM, flattened control) | 2 |
| D4 physics LSTM (tuned L1–L5, controlled L2–L5) | 9 |
| **D5 physics-guided structural models (P1–P5; P0 is D1/MLP)** | 5 |

**D5 is treated as the key physics-guided structural model.** Its multiscale baseline P2 and structurally regularised hybrid P4 get their own subsection. **D5/P3, the unregularised hybrid, is the matched comparator for P4's structural-regularisation benefit**, so P3 is reported beside P4 in that subsection although it is not a panel member. That subsection reports the fitted variance shares and the P4-vs-P3 QLIKE evidence from the original D5 family (4 of the 5 D5 Holm rejections). D5 is also compared descriptively with GARCH: both are variance-space predictors with a square-root map to volatility, and B4 and P2 share an intercept-plus-dynamic-terms structure.

**Finance stream, eligible models** (all on development-1008, primary mapping, M window):
- F2: B1 HV22, B2 EWMA 0.94, B2b EWMA-ML, B3 ARCH(1), B4 GARCH(1,1)-N.
- F3: A1–A5 and F3 selected.
- F4: GX-H, GX-PE, GX-D, GX-RV, GX-ALL, the three LOO arms and GX-selected.

The secondary mapping and the L window appear as sensitivity columns, never as separate leaderboard entries.

**Representative panel: 22 members (14 ML, 8 finance)**, for detailed figures and interpretation (fixed before any F7 number):

| Stream | Panel member | Why |
|---|---|---|
| ML | Ridge/E0 Conventional | conventional reference; lowest MAE |
| ML | Ridge/E3 Absolute Physics | lowest ML RMSE |
| ML | Ridge/E5 All Physics | lowest ML QLIKE |
| ML | XGB/tuned/X1, XGB/tuned/X3 | tree reference and the absolute-Hurst augmentation |
| ML | D1/MLP | neural reference |
| ML | D2/tuned/M10 | documented deterioration with all physics |
| ML | D3/LSTM | recurrence |
| ML | D4/tuned/L1, D4/tuned/L5, D4/controlled/L5 | matched LSTM reference, combined physics, and the floor-hit case |
| ML | D5/P2, D5/P4, D5/P5 | multiscale baseline, structural hybrid, generic positive control |
| Finance | B2 EWMA 0.94, B4, A1, A4, F3 selected | conventional benchmarks, heavy-tailed, asymmetric and selected models |
| Finance | GX-H, GX-RV, GX-ALL | physics GARCH-X, its RV control and the exploratory QLIKE leader |

## 4. Planned descriptive outputs

1. **Joint five-day leaderboard** (91 rows plus sensitivity columns): pooled and per-fold RMSE, MAE and QLIKE, with ranks; and the per-model counts of negative forecasts and QLIKE floor hits.
2. **Loss trade-offs.** Each model's position on the RMSE, MAE and QLIKE ranks. Rank and loss changes for matched physics augmentations (from `physics_augmentation_matrix.csv` and the F4 arms against B4), shown side by side but not pooled.
3. **Regime tables** for all 91 models: n, RMSE, MAE, QLIKE, forecast/target ratio and severe under-prediction. Observable regimes and the retrospective extreme subset are shown separately. ML values come from `robustness/regimes.csv`; finance values from `f6_results.json`.
4. **Stress concentration.** Each model's share of squared loss in its worst 5% of origins (`robustness/error_concentration.csv` for ML; F6 for finance).
5. **Physics-descriptor evidence across streams.** One table: Ridge, XGBoost, MLP, LSTM, D5 structural guidance and GARCH-X. It gives the matched change in each loss and the original-family test outcome. For attribution it uses the D6-B shares, labelled by method.
6. **Panel figures (aggregate only).** Pooled loss bars, per-fold loss lines and a regime × model QLIKE/MAE heatmap.
7. **Independent per-origin regime membership check** (the open item from F6 §1), only if the private files in §5 are provided.

Every quantity is a pooled, per-fold or per-regime aggregate. Rankings are descriptive and are labelled as minima over many configurations, with selection bias.

## 5. Data sources

**Committed aggregates (primary; no private files needed):**
- ML: `results/tables/consolidated/{master_scores, model_registry, model_leaderboards, physics_augmentation_matrix, statistical_evidence, bootstrap_evidence, population_registry, historical_holdout, research_claims_matrix}.csv`; `results/tables/robustness/{regimes, regime_thresholds, error_concentration, floor_failure, bias, calibration, fold_stability, mapping, tradeoffs}.csv`; and `results/tables/deep_learning/d5_{scores, dm, bootstrap, contributions, coefficients, corrections, regimes}.csv`, `d3_*` and `d4_*` score, DM and regime tables.
- Finance: `results/tables/finance/f2–f6_results.json`.

**Private per-origin files**, needed only for item 7 and for the ML side of per-origin joint statistics. Each is read only after its SHA-256 is verified, and none is committed:

| File | Archived SHA-256 |
|---|---|
| `results/tables/deep_learning/private/d1/fold{1..4}_forecasts.csv` | in `d3_reproducibility.json` (`private_reference_sha256`) |
| `results/tables/deep_learning/private/d2/forecasts.csv` | from Researcher 1's handoff manifest or D6-C receipt |
| `results/tables/deep_learning/private/d3/forecasts.csv` | `9abbb39de3a670f618904e04987f3cdea88e4ee7bf89c0e237c14c9310eb8207` (`d3_reproducibility.json`) |
| `results/tables/deep_learning/private/d4/forecasts.csv` | `81b7e8ad6d9c20bff4eae218ff0a25814d0d9a36acbea05d7a0bfe9d94128d35` (`d4_reproducibility.json`) |
| `results/tables/deep_learning/private/d5/forecasts.csv` | from Researcher 1's handoff manifest or D6-C receipt |
| `results/tables/xgboost/physics/predictions.csv`, `fixed_predictions.csv` | `d3_reproducibility.json` |

Of these, only `private/d1/` is in this checkout. **If Researcher 1 does not supply the D2–D5 files, item 7 stays open and is reported as such.** Everything else in §4 is then computed from committed aggregates, with the source of each number labelled.

## 6. Preserved distinctions

- **Statistical families.** The finance 60-test (C1–C5) and 72-test (F4) families and the ML families (XGBoost 228, D1 36, D2 108, D3 48, D4 48, D5 48) are reported as archived. Families are never pooled and nothing is re-corrected. F5 diagnostics stay unadjusted, and F6 and F7 stay descriptive.
- **Mapping.** The finance primary mapping is sqrt of the summed expected variance (QLIKE-consistent); the secondary is Monte Carlo E[sqrt Σr²]. ML models produce direct volatility forecasts, mostly trained on squared error, and D5 uses a staged variance fit with a square-root map. Every cross-stream table is footnoted with this.
- **Feature timing.** F4 uses one more session of physics information than the ML stream (physics row t+1 for σ²_{t+1}, computed from returns up to t), and GX-RV uses RV22_past row t−1. ML uses physics row t (lag 1) and RV22_past row t (lag 0).
- **Negative forecasts and floor.** D4/controlled/L5 has one negative forecast and a floor hit; its official pooled QLIKE of 893,101.949 is retained in every aggregate, and medians or ranks are added alongside rather than instead. No finance model has a floor hit.
- **Validation exceptions:**
  - fold-1 B4 reproduction check 1 at 1.02e-4 (`b4_reproduction_all_folds: false`);
  - the Mathematica FindMinimum warning on F4 fold 2 GX-D;
  - the IG coordinate-resolution warning (13 discrepancies);
  - the discarded 16.68% M10 figure;
  - the five final targets that cannot be reconstructed inside the snapshot;
  - F6 regime membership verified only from aggregates, pending item 7.
- **F5 one-day risk** gets its own section and table. It never enters the five-day leaderboard or its rankings.
- **F6 interpretive corrections** (20:22 IST), carried into F7 wording:
  - "outside the retrospective extreme subset" does not mean "calm";
  - the permutation-entropy shift is a plausible partial explanation, not a causal one;
  - weak correlation with RV22 does not establish incremental predictive information;
  - diffusion is computed from the signed-return log-price path;
  - aggregate-based and per-origin membership verification are kept distinct.

## 7. Implementation and checks

- **Numerical tolerances for score reproduction:**
  - Same environment (finance ledgers vs `f2`–`f6_results.json`): |Δ| ≤ 1e-12.
  - Cross-environment (ML scores recomputed in `.venv-finance`, Python 3.13.3, from the private archives vs `master_scores.csv`, produced in Researcher 1's environment): |Δ| ≤ 1e-12 + 1e-9·|reference| for RMSE, MAE and QLIKE. Only summation order and library versions differ.
  - Regime statistics vs `robustness/regimes.csv`: the same cross-environment tolerance. Counts must match exactly.
- **Regime-table coverage:** `robustness/regimes.csv` must contain every one of the 71 configurations in each of the 4 regimes, with n = 129 / 224 / 655 / 140.
- **Labelling:** every F7 table states whether a value is an archived aggregate (read from a committed table) or a newly computed per-origin statistic (from the ledgers or private archives).
- One script, `python/finance/run_f7.py`, run in `.venv-finance`. It verifies:
  - the snapshot checksum, and the checksum of each private file before parsing it;
  - that the finance pooled scores reproduce from the ledgers to 1e-12;
  - that the ML pooled scores match `master_scores.csv` exactly where per-origin files are used;
  - that the regime counts equal 129 / 224 / 655 / 140.
- Outputs:
  - `results/tables/finance/f7_results.json` and `f7_*.csv`, aggregate only;
  - aggregate figures in `results/figures/finance/f7_*`;
  - `docs/finance/F7_results_report.md`.
- Privacy audit before commit: no dates, no per-origin rows, and the private folders still ignored.

## 8. How the drafts will be updated after F7 runs

- **[F7_scientific_synthesis.md](F7_scientific_synthesis.md)** will be rewritten from F7 outputs:
  - add D3, D4 and D5, with D5 as the key physics-guided structural model;
  - use the full 71-model registry with the representative panel;
  - move the leaderboard and regime tables to the F7 tables;
  - keep the F4 six points, the F6 corrections and §8's limitations;
  - remove the DRAFT banner only after joint approval.
  `build_synthesis_tables.py` and its two synthesis CSVs will be superseded by `run_f7.py`. They stay committed, marked as the pre-plan draft.
- **[F7_integration_inventory.md](F7_integration_inventory.md)** will add:
  - F7 scripts, outputs and figures (via regenerated `finance_inventory.csv`);
  - the private D-stream files actually read, by path and checksum only;
  - the result of the membership check (or its open status).
- **[F7_reproducibility_report.md](F7_reproducibility_report.md)** will add:
  - the F7 step to the execution order;
  - the private-file checksums verified;
  - the F7 commit;
  - any new numerical exceptions.

## 9. Stopping point

After the plan is approved: write and run `run_f7.py`, update the three documents, audit, commit and push to `research/financial-econometrics`, and stop for joint review. **Nothing is merged into `main` without explicit approval from both researchers.**

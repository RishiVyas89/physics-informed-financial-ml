# D5 integration and physical interpretation

The clearest benefit of structural regularization was a 3.01% reduction in pooled variance QLIKE against the same hybrid with an unpenalized correction. Its pooled RMSE increased by 0.81%. The generically regularized positive MLP achieved lower pooled RMSE, MAE and QLIKE than the structurally regularized hybrid. Overall forecasting superiority of physics-guided neural forecasting remains unestablished.

## Forecast accuracy

All six groups use the same 1,008 development scoring origins. The table rounds for display. The accepted CSV retains the original precision. [Pooled and fold-specific results](../results/tables/deep_learning/d5_scores.csv)

| Group | RMSE | MAE | Variance QLIKE |
|---|---:|---:|---:|
| P0 Archived conventional MLP | 0.016340179 | 0.009126948 | 0.653590895 |
| P1 Positive MLP | 0.014872205 | 0.008395426 | 0.616949115 |
| P2 Multiscale baseline | 0.016055010 | 0.009856425 | 0.541060488 |
| P3 Unregularized hybrid | 0.016477022 | 0.009132900 | 0.664779592 |
| P4 Structurally regularized hybrid | 0.016610380 | 0.009065057 | 0.644754078 |
| P5 Generically regularized positive MLP | 0.014868541 | 0.008390623 | 0.616430937 |

P2 had the lowest pooled QLIKE. Historical Ridge retained lower RMSE and MAE than every D5 group on the aligned scoring dates. These historical comparisons are descriptive. P0's historical search also limits attribution of P0–P1 differences to positivity. [Historical reference scores](../results/tables/deep_learning/d5_references.csv)

Five of 48 primary DM tests passed global Holm adjustment. Four favored P4 over P3 on QLIKE at Bartlett bandwidths 4, 10, 20 and 40. These are four sensitivity checks on the same paired forecast contrast. The fifth favored P4 over P2 on absolute error at bandwidth 40 (adjusted p = 0.02746). No P4–P5 or P4–P1 test rejected after adjustment. Equivalence was never tested. Of 36 pointwise bootstrap intervals conditional on the fitted forecasts, nine favored P4, fourteen favored a comparator and thirteen included zero. [DM results](../results/tables/deep_learning/d5_dm.csv) · [Bootstrap intervals](../results/tables/deep_learning/d5_bootstrap.csv)

## What the decomposition measures

P2 combines daily, weekly and monthly squared-return proxies and an intercept with nonnegative coefficients. The weights have a free sum. Multiplication by five converts the fitted daily variance scale to the forecast horizon. Averaging each component's share of each origin's fitted variance gives 46.72% weekly, 38.29% intercept, 9.86% daily and 5.13% monthly. Taking a square root gives volatility. The four variance shares have no additive volatility interpretation. Overlapping return windows also prevent interpreting these weights as independently identified physical processes. [Coefficients](../results/tables/deep_learning/d5_coefficients.csv) · [Contributions](../results/tables/deep_learning/d5_contributions.csv)

Positivity in P1 and P5 comes from the output transformation. P5 adds ordinary shrinkage of network weights. P3 and P4 multiply a frozen, training-only P2 forecast by exp(g), with g bounded by ±log(2). P4 penalizes mean squared g, shrinking predicted departures from P2. The factor-of-two bound is a modeling choice. Equal numerical penalty strengths in P4 and P5 act on different quantities. This theory-guided architecture uses an empirical multiscale hypothesis; there is no PDE residual, universal market law or architectural novelty claim. [Derivation](d5_design.md) · [Literature and source-access record](d5_literature.md)

P4's mean absolute log correction was 0.1783. Only 18.95% of seed-origin corrections were positive. Observed multipliers ranged from 0.50054 to 1.78831 within the permitted range 0.5–2. At the prespecified threshold of 95% of the log bound, 0.40% approached the lower end and none approached the upper end. P2 fits variance-space squared error, whereas neural training scores volatility error. Concavity gives E[√V | I] ≤ √E[V | I]. Predominantly downward corrections are compatible with compensating for that objective mismatch. Omitted nonlinear relationships and estimation error also enter the correction, so the mechanism is causally unidentified. [Fold and regime distributions](../results/tables/deep_learning/d5_corrections.csv)

## Extreme conditions and limitations

Among 140 retrospectively selected extreme origins, P4 had RMSE 0.039958 and 53 forecasts below half the realized volatility. P5 had RMSE 0.035414 and 42 such underpredictions. P2 had the lowest numerical extreme QLIKE. Training data determine the extreme threshold, but membership requires subsequently realized volatility. In contrast, prospective low/medium/high classification uses trailing volatility. Fold 2 contained zero low-regime scoring origins. The aggregate tables record zero counts and leave unavailable statistics blank. These repeatedly explored development results remain exploratory. The final five development target labels retain their reconstruction limitation. The original test period remains excluded and was previously evaluated for Hurst alone. [Regimes and tail errors](../results/tables/deep_learning/d5_regimes.csv)

## Integration verification

| Check | Finding |
|---|---|
| Inventory and authorization | PASS. All 27 accepted paths, byte counts and SHA-256 digests matched (585,901 bytes). The separate researcher approval and saved audit agree with the approved protocol checksum. |
| Archived fits and baseline | PASS. All 240 neural and eight structural payload checksums matched. Nonnegativity, coefficient values, complementary slackness and training/evaluation variance reconstruction were checked from archived values. |
| Selection and reload | PASS. All 32 ranking rows and their seed-specific epochs agreed with archived fits and the accepted ranking audit. All 80 outer models had verified prediction reloads in the accepted audit. This integration used that evidence. |
| Targeted replay | PASS. The 13 distinct original replay keys matched the saved receipts, including the two first-slot fits from a separate approved-parent checkout and independently restored CPU environment. No financial refits were required for this review. |
| Statistics and diagnostics | PASS. Recalculation reproduced all 48 Holm-adjusted p-values. All 36 interval signs, outer variance shares, hybrid forecast decompositions, correction bounds and pooled-direction findings agreed with the aggregate tables. The accepted audit independently checked HAC and block resampling. |
| History, data and environments | PASS. Historical research hashes, D4 inventory, original README, both installed inventories, private reference digests, snapshot checksum and reference alignment passed. The verifier reconstructed 2,985 of the 2,990 development labels from in-snapshot future returns. |
| Runtime | PASS. Original runner elapsed 456.28 s and process CPU 879.84 s. Main/clean audit runners elapsed 23.87/13.05 s. Peak observed runner working set was 409.3 MiB. The execution record reports zero matching Windows standby/resume events during this interval. |

## Restoring working-tree bytes and evidence

1. Use a separate Windows checkout at `ac8cfd9b0909b7b9bc2697e83ab114769080cf50`. Leave its README at that parent. Restore the 27 D5 rows from the research bundle; retain the 171 parent paths at parent versions. The byte inventory describes these 198 files. With Git newline conversion enabled, canonical text blobs can differ from working-tree hashes. For text, normalize CRLF to LF in memory, then restore the listed style (mixed files use one-based CRLF line numbers). Preserve BOM, encoding and final newline. Binary bytes must match exactly. Verify each length and digest before use. [Byte-level inventory](d5_reproduction_files.csv)
2. Verify the candidate bytes against SHA-256 `23e0f709d20558d7736c65ee206fe5f51243360965756840702b5c04ce40af33`. Keep the separate approval as the execution record. The historical runner checks the parent, tracked diff and original absolute deadline. [Protocol](../python/deep_learning/d5_protocol.json) · [Researcher approval](../results/tables/deep_learning/d5_approval.json)
3. Restore the authorized development snapshot at the protocol's path and verify its SHA-256 before parsing. Restore the private D1–D4 forecasts and private review inventories named in the historical runbooks. Keep the wheelhouse private. Restore the original package inventory and provision the locked D0 CPU environment under CPython 3.14.6. Compare pip freeze --all line for line, check the wheel hashes, and run pip check. Use a separately provisioned CPU environment for the clean first slot. [D3 environment restoration](d3_integration.md) · [D4 inputs](d4_integration.md) · [D5 commands and environment variables](d5b_methodology.md)
4. For an evidence-only reproduction, restore private/d5/fits.sqlite3 under results/tables/deep_learning (accepted local SHA-256 `eaa5894b18d5ab44dd0950ea6fd2651a41a68f2e676884ae210b387bf5020cbf`), both main runner summaries and the clean checkout's nested clean summary. Use verify_d5.py, evaluate_d5.py and report_d5.py in the scratch checkout. Compare scientific tables, keys, model settings and forecast values. A full financial training replay requires a new authorized window. Timing and rendering can vary. [Execution audit](../results/tables/deep_learning/d5_audit.json) · [Complete scientific report](../results/tables/deep_learning/d5_results.md)

The proposed commit contains aggregate tables, scientific code, figures and documentation. Dated forecasts, fitted models and scalers, databases, maps, environments, wheelhouse, local approval inventories and all nine pre-existing excluded files remain local.

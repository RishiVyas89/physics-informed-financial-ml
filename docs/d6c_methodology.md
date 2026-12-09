# D6-C methodology and reproduction

D6-C is a descriptive analysis of 71 unique archived configurations on 1,008 development scoring origins. It retains the chronological outer folds and the historical differences in training populations, feature availability, selection policy and architecture. Ridge and XGBoost forecasts use the matched tabular eligibility rules. D3 and the rematched D4 L1 use different sequence-eligible training populations, which also affect selected settings. The original test period is outside this analysis. The Hurst-only original holdout comparison remains in its historical report.

## Frozen protocol

The protocol and its checksum were saved before running robustness diagnostics. Its 16-model panel was resolved from the accepted D6-A registry. All 71 unique aligned forecasts contribute to inexpensive aggregate diagnostics. The fixed and tuned XGBoost configurations and the controlled and tuned neural augmentations remain distinct throughout. The matched baseline is used for within-phase comparisons. D5 P1 is the conventional positive-output comparator. The focused D5 table additionally compares P2 to P5 and P4 to P3. [Protocol](../python/deep_learning/d6c_protocol.json) · [Checksum](../results/tables/robustness/protocol.sha256)

The target is the square root of the sum of the next five squared daily log returns. Errors use stored volatility forecasts minus the target. RMSE and MAE use the original volatility units and retain negative forecasts. Variance QLIKE uses the ratio of realized variance to forecast variance, with the forecast in volatility units floored at 10⁻⁶ before squaring. QLIKE equals that ratio minus its natural logarithm minus one. Severe underprediction means a raw forecast less than half the realization. A lower loss difference favors the named model. A pooled RMSE is calculated over squared errors across all origins before taking the square root. Fold arithmetic means are provided separately.

The unified observable regimes reuse D4 outer-training trailing 22-session realized-volatility terciles, after removing the first 19 training origins to match D4 sequence eligibility. The lower and middle groups include their upper boundaries. Membership uses the trailing measure available at the origin. D5 used its own outer-training population for observable terciles, so its archived observable bins need not agree. For the retrospective extreme subset, the realized *forward* target meets or exceeds the D4 outer-training target 95th percentile. The 140 memberships agree exactly with the D4 and D5 archives. Future realized volatility is needed for this label.

Calibration sorts each model's forecasts over the pooled scoring origins, breaks forecast ties chronologically and uses ten approximately equal-count bins. Each bin reports count and the two means. The points summarize the archived development forecast and can differ in forecast range and observations by model. The analysis fits no recalibration. Worst-origin shares rank each loss separately, break ties chronologically and use the ceiling of 1%, 5% and 10% of 1,008. Consecutive runs break at fold boundaries and missing trading sessions. Observable volatility direction compares trailing five-session volatility to its value at the immediately preceding exchange session. Retrospective direction compares next-five-session with trailing-five-session volatility at the origin. A calendar or market event association is outside the scope of these diagnostics.

Absolute and squared errors emphasize different tail deviations. QLIKE responds asymmetrically to reciprocal variance ratios for a realized observation, especially when forecasts approach the floor. The trade-off table partitions mean paired loss differences by forecast-error category, unified regime, extreme membership and floor use. Each partition is checked for full contribution accounting. Public tables suppress detailed partition metrics for groups under five observations, including the singleton floor-hit cell. The full-population aggregates retain all observations.

## Clean-output regeneration

Use Windows PowerShell from the repository root with the audited [D0 dependency lock](../requirements-dl.txt) and the instructions for restoring the private inputs in the phase documentation. Retain the original Python inventory and use the audited deep-learning environment for the following commands. Restore the approved development snapshot and the authorized private reference forecasts. D6-C compares 15 forecast archives and uses the accepted D6-B explanation checkpoints and receipts for the targeted IG review. The private receipt records exact archived hashes. Where older runs lack independently published forecast digests, the current hashes plus exact target and archived score reconciliation verify the retained copies. Source model restoration for the bounded review uses the D1 checkpoints and D2 and D5 experiment records described in D6-B. Reuse those existing fitted artifacts. The analysis has no data acquisition or model-training step.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv-dl/Scripts/python.exe python/deep_learning/robustness_d6c.py
.venv-dl/Scripts/python.exe python/deep_learning/review_d6c.py
.venv-dl/Scripts/python.exe python/deep_learning/report_d6c.py
.venv-dl/Scripts/python.exe python/deep_learning/verify_d6c.py
```

The verifier runs the analysis, targeted review and figure generator in a new temporary output location. It requires exact CSV byte equality and checks regenerated PDF structure. It reports PDF byte equality separately. The developer machine runtime and peak memory describe the analysis, not the training or deployment cost of the historical estimators. To retain dated failure records, explicitly supply an empty ignored output path to the robustness runner with `--private`. Preserve raw and processed market data, archive receipts containing private paths, dated failure lists, saved fitted weights, scalers, experiment databases and environments privately. Public outputs are aggregate diagnostics.

The archived development snapshot contains 2,990 rows and 28 columns. Its first 2,985 five-session targets can be reconstructed internally. The final five require returns beyond the snapshot and are retained as archived targets. Forecast dates and fold IDs align exactly. Trading-session coordinates are checked where present in the archives and resolved by exact date join to the verified snapshot otherwise. The 1,008 scoring origins include five missing trading sessions in their chronological span. Five-session targets may overlap. Chronological folds share historical periods and do not represent independent markets.

[D6-A registry methodology](d6a_methodology.md) · [D6-B explanation methodology](d6b_methodology.md) · [D6-C scientific results](../results/tables/robustness/d6c_results.md)

[Reproducibility manifest](../results/tables/robustness/reproducibility.json)

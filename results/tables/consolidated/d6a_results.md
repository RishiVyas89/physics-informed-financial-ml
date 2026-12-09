# D6-A consolidated development evaluation

Across 71 configurations evaluated on the same 1,008 development origins, the lowest pooled RMSE, MAE and variance QLIKE belonged to three different Ridge specifications. The numerical advantage from adding physics descriptors depended on which loss, model and training policy was compared. These retrospective ranks describe a repeatedly explored sample. They supply neither a prospective selection rule nor a universal best model.

| Loss | Lowest archived or archive-recomputed value | Configuration | Trade-off against conventional Ridge |
|---|---:|---|---|
| Five-session RMSE | 0.014383743 | Ridge with absolute-return Hurst and permutation entropy | RMSE fell 1.43%, MAE rose 1.77% |
| Five-session MAE | 0.008341934 | Conventional Ridge | No feature augmentation required for this minimum |
| Variance QLIKE | 0.491398429 | Ridge with all Hurst, entropy and diffusion descriptors | QLIKE fell 41.50%, RMSE rose 7.35% |

RMSE and MAE use decimal, unannualized volatility. QLIKE acts on variance. The complete rankings include all 71 distinct entries and prespecified descriptive subsets. The representative figure shows a fixed list of family benchmarks. [Leaderboards](model_leaderboards.csv) · [Master scores](master_scores.csv) · [Model registry](model_registry.csv)

## From physical descriptors to forecasting

1. **Measurement and historical baselines.** The five-session target is the square root of the sum of the next five squared daily log returns. The preliminary single-split benchmark compared persistence, a training mean, linear HAR-type regression, a conventional linear model, Ridge, random forest and XGBoost. The historical Hurst experiment separately refitted conventional and augmented Ridge on its matched sample. On the original 750 holdout dates, absolute Hurst reduced RMSE from 0.009039 to 0.009005 and increased QLIKE from 0.382570 to 0.398405. None of its three tests passed Holm correction. These numbers come exclusively from committed aggregates. The later D1 MLP has its own nested development protocol. [Historical holdout table](historical_holdout.csv) · [Feature definitions](feature_dictionary.csv)
2. **Feature validation.** DFA estimates fluctuation scaling after detrending; its synthetic validation varies fractional Gaussian noise H and sample size. Normalized permutation entropy measures ordinal pattern diversity. The archived m=4 entropy was 0.99972 for white noise and 0.34292 for a periodic sine signal. Diffusion scaling measures the log–log MSD slope. At synthetic H=0.5, a 2,048-observation window gave mean raw and centered slopes 0.9951 and 0.9896 against expectation 1. Centering suppresses drift sensitivity but can introduce finite-sample bias. These checks support distinctions between the estimands. Correlated rolling features need not supply independent predictive information. [Claims and evidence](research_claims_matrix.csv)
3. **Classical forecasting.** Ridge had lower RMSE in all ten tuned XGBoost feature-matched comparisons. Absolute Hurst alone reduced XGBoost RMSE under both fixed and tuned settings. Tuned RMSE fell 3.56% and QLIKE fell 21.67%, while MAE increased. None of the 228 Holm-adjusted XGBoost tests rejected. The fixed comparison uses X0 settings and the tuned comparison uses its independently selected conventional baseline. [Matched percentage changes](physics_augmentation_matrix.csv)
4. **D0–D2.** D0 established deterministic CPU execution, training-only preprocessing and reference alignment. D1's conventional five-seed MLP had pooled RMSE 0.01634018, MAE 0.00912695 and QLIKE 0.65359090. No D1 test passed Holm correction. None of the nine independently tuned D2 augmentations improved pooled RMSE or MAE. Tuned M9 reduced QLIKE by 3.24%. Controlled M6 reduced RMSE by 5.18% while increasing QLIKE by 12.38%. All 42 adjusted D2 rejections favored the conventional MLP.
5. **D3–D4.** The conventional LSTM had lower pooled MAE than D1 and lower seed dispersion than its flattened control. Its pooled RMSE exceeded the flattened control's despite lower RMSE in three folds. The control inherited LSTM settings, had its own stopping epochs and only approximate parameter matching. D4 retuned L1 on a common sequence population with 19 fewer training origins per partition. Tuned diffusion reduced matched RMSE by 0.12% while increasing MAE and QLIKE. All controlled D4 augmentations worsened all three pooled losses. One negative controlled combined-physics forecast activated the frozen QLIKE floor, producing **893,101.948965**. The registry retains the full value. Matrix colors clip at ±20 percentage points; labels retain the signed changes, using scientific notation for the largest value. Neither D3 nor D4 had a Holm rejection.
6. **D5.** Nonnegative daily, weekly and monthly squared-return terms plus an intercept form a five-session variance forecast. The fitted baseline takes its square root. The hybrid then applies a neural multiplier bounded between 0.5 and 2. P4 penalizes squared log corrections; P5 penalizes weights in a positive MLP. P4 reduced QLIKE by 3.01% against P3 while increasing RMSE by 0.81%. Four adjusted QLIKE results are bandwidth checks on that same paired contrast. A fifth adjusted test favored P4 over P2 on absolute error at bandwidth 40. P5 had lower pooled RMSE, MAE and QLIKE than P4. P2 had the lowest numerical D5 QLIKE, 0.541060. P0 is the archived D1 MLP. [Exact D5 results](../deep_learning/d5_scores.csv)

Mean D5 fitted variance shares were 46.72% weekly, 38.29% intercept, 9.86% daily and 5.13% monthly. They add in variance space. P4's mean absolute log correction was 0.1783; 18.95% of corrections increased the baseline, 0.40% approached the lower bound and none approached the upper bound. A variance-space estimator followed by a square root need not minimize volatility RMSE. Predominantly downward corrections are compatible with that mismatch; the experiment does not identify its cause. The bound is a modeling assumption and overlapping scales preclude independent physical-process identification. [D5 physical interpretation](../../../docs/d5_integration.md)

## Comparability and inference

Canonical development folds have 252 scoring origins each, with five intervening sessions at inner/outer boundaries. A five-session scoring gap lies inside fold 2. D3 preserves snapshot supervised counts using eligible historical contexts. D4 changes the training intersection; D5 restores snapshot counts. The same scoring dates support paired descriptive comparisons even when training rows, selection budgets, input transformations, target-space objectives or initialization differ. D5's 140-origin extreme subset uses the subsequently realized target and is retrospective. The final five development targets cannot be reconstructed solely from future returns in the approved snapshot.

| Archived Holm family | Tests | Adjusted rejections at 5% |
|---|---:|---:|
| XGBoost | 228 | 0 |
| D1 | 36 | 0 |
| D2 | 108 | 42 |
| D3 | 48 | 0 |
| D4 | 48 | 0 |
| D5 | 48 | 5 |

These are separate multiplicity families. The evidence registry also retains the earlier, unadjusted Ridge families and historical holdout summaries. The older Ridge intervals quantify percentage change and use within-fold blocks; later intervals quantify metric differences and preserve contiguous session segments. Bootstrap intervals are pointwise and conditional on fitted forecasts. Failure to reject is compatible with a range of effect sizes. [DM evidence](statistical_evidence.csv) · [Bootstrap evidence](bootstrap_evidence.csv)

## Workload and attribution readiness

D1–D5 used 340, 3,240, 380, 1,780 and 240 original neural fits respectively: **5,980 in total**, of which 680 were final outer fits. The 131 targeted fresh refits, the separate 340-fit D1 and 3,240-fit D2 clean reproductions and D5's eight deterministic structural solves have distinct accounting. D4 elapsed training spanned host standby; the 8 h 26 min upper bound cannot be interpreted as awake CPU cost. [Workload registry](computational_workload.csv)

The local inventory supports saved-model work for 36 tuned physics boosters and the neural outer states. The first D6-B questions are how stable model attributions are across folds and seeds, whether conclusions survive plausible training-background choices, and how temporal/feature grouping changes an explanation. Development Ridge coefficient/scaler pairs and saved conventional/fixed boosters were not identified. Exact fitted-model explanations for those missing artifacts would require restoration or separate authorization. No new attribution was calculated. [Asset inventory](explainability_asset_inventory.csv) · [Methods and reproduction](../../../docs/d6a_methodology.md)

## Aggregate figures

- Representative aligned forecasts ranked separately by [RMSE](../../figures/consolidated/representative_rmse.pdf), [MAE](../../figures/consolidated/representative_mae.pdf) and [variance QLIKE](../../figures/consolidated/representative_qlike.pdf).
- Matched feature comparisons by [RMSE change](../../figures/consolidated/augmentation_matrix.pdf) and [MAE and QLIKE changes](../../figures/consolidated/family_differences.pdf).
- [Archived Holm evidence](../../figures/consolidated/archived_evidence.pdf), [original neural training workload](../../figures/consolidated/neural_workload.pdf) and [six-group D5 comparison](../../figures/consolidated/d5_comparison.pdf).

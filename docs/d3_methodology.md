# Conventional sequence forecasting design

D3-A investigates whether the conventional predictors support the prespecified sequence experiment. D3-B requires separate approval. The design parent is abbdb7ffa3710c5727641a2373cf21ed120fe163. The [candidate protocol](../python/deep_learning/d3_protocol.json) sets the architectures, grid order, seeds, optimization policy and comparison family. [Design evidence](../results/tables/deep_learning/d3_design_report.md)

## Chronology and eligible labels

Verify the development CSV SHA-256 before parsing. The eight ordered columns are the close-to-close log return, its first and second lags, absolute current return, trailing 5- and 22-session root sums of squared returns, demeaned 20-session return standard deviation with divisor 19, and ten-session log price change. All are observable at the close of the origin. The label is the root sum of the next five squared returns, in unannualized decimal units. The terminal five development labels retain the archived provenance limitation. [Feature dictionary](feature_dictionary.md)

Use the full snapshot for historical predictors. Use the D1 matched sample for supervised origins. Apply the historical folds before sequence eligibility. An origin at row t requires all eight finite predictors for sessions t−L+1 through t inclusive in ascending time and the D1 feature order. Assign exclusions first to insufficient history, then a session discontinuity, then nonfinite predictors. Intersect the two eligible origin sets separately within each original partition. Private maps store full-snapshot row numbers with the final element identifying the origin.

Historical session_position is the dated row rank in the full sorted development CSV. The separate calendar check reconstructs open weekdays, including early closes, regular exchange holidays, the two Hurricane Sandy closures and the December 2018 mourning closure. It checks every snapshot date between its endpoints against that reconstruction. This is limited to this market and historical interval. The raw-date audit and lagged-return consistency provide supporting evidence. Five missing positions in the pooled scoring sample are present in the snapshot as predictor context. [Historical data audit](data_log.md) · [Exchange holiday rule](https://www.nyse.com/publicdocs/nyse/regulation/nyse/NYSE_Rules.pdf#page=44) · [December 2018 closure notice](https://www.nyse.com/publicdocs/nyse/markets/arca-options/rule-interpretations/2018/NYSE%20Arca%20Options%2018-06.pdf)

Each outer and inner boundary has five intervening sessions. The final training label ends before the next partition's first origin. A validation or scoring sequence may contain observable predictors from earlier training or purge rows. Only eligible supervised labels enter objectives. For each training partition, fit one StandardScaler on the union of distinct sessions in both permitted training maps, and compute the target mean on eligible training labels. Use the shared scaler for every candidate and the control. Recompute both scales on outer training rows for refits. The unique 20-session context contains the 5-session context; overlapping windows never multiply row weights in the scaler.

## Training and inference design

Build the default CPU PyTorch LSTM first, then its default scalar linear head. Process independent windows with implicit zero initial hidden and cell states. No state survives a minibatch. The control flattens oldest to newest, with feature index varying fastest, then applies Linear, ReLU and Linear. Retain the final partial minibatch. Every fit reseeds Python, NumPy and PyTorch, and shuffles sample indices through a separate seeded CPU generator. Train float32 with AdamW on scaled-target MSE and evaluate original-unit predictions in float64. The 16 configurations vary length slowest, then hidden size, learning rate and weight decay. Each candidate uses all five seeds. Use the earliest strictly lowest validation RMSE per seed, patience 20 and a 200-epoch cap. Rank by five-seed mean-forecast RMSE, parameter count and grid ID. Reinitialize each outer fit and inherit its own seed's selected epoch.

The secondary flattened control inherits the fold winner's length, hidden-size correspondence, learning rate and decay. Its five inner fits select stopping epochs, followed by five fresh outer fits. Different parameter counts, inductive biases and asymmetric tuning limit architecture-only attribution.

On identical held-out development origins, compare the raw LSTM ensemble to conventional Ridge, fixed XGBoost, tuned XGBoost and conventional MLP. Retain raw RMSE/MAE, variance QLIKE with a 1e-6 forecast floor only for that loss, negative and floor counts, individual seed metrics and dispersion. Use training lagged-RV terciles and a training-target 95th-percentile cutoff for retrospective extreme-volatility diagnostics as in D2. Form LSTM-minus-reference paired SE, AE and QLIKE differences. Use actual session distances for Bartlett HAC (4, 10, 20, 40) and one Holm family of 48 tests. Construct 36 pointwise conditional paired intervals using 5,000 resamples, seed 42 and contiguous within-fold blocks (5, 20, 60). Take RMSE after resampling mean squared losses. Control and regime analyses remain descriptive. Development comparisons are exploratory.

## Reuse and verification

D1/D2 supply the matched loader, fold generator, reference alignment, optimizer settings, seed policy, strict checkpoint, ranking, arithmetic ensemble and original-unit metrics. The corrected XGBoost HAC and bootstrap functions already accept session positions. The D1 inference wrapper hard-codes three references and family sizes; D3-B must call the underlying functions for four references. D1's StandardScaler, tensor conversion and network builder assume two-dimensional snapshots. D3 scales unique two-dimensional context rows, transforms windows back to sample × time × feature, and uses sequence-specific models. The D2 transaction design is a template for future private fit persistence. The D0 verification runner writes historical metadata, so use read-only inventory comparisons at this checkpoint.

Run from the repository root using the verified environments and private D1 development references.

~~~powershell
$env:PYTHONHASHSEED='42'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$py='.\.venv-dl\Scripts\python.exe'
& $py python/deep_learning/verify_development.py
& $py python/deep_learning/verify_d3_design.py
& $py python/deep_learning/test_d3.py
& $py python/deep_learning/benchmark_d3.py
~~~

## Bounded D3-B audit proposal

Recompute every stored inner trial's stopping decision and retained forecasts, all 64 candidate-fold ensemble scores, four winning configurations, seed budgets, metrics, regime summaries, 48 DM tests and 36 intervals. Reload all 20 LSTM and 20 control outer fitted states and scalers. Check the complete environment, data, Git and private artifact inventories. Use direct alignment, manual window indexing, unique-session moment calculations, dense Bartlett kernels and direct paired resampling as independent mathematical checks.

Prespecify five audit slots (fold, seed, fixed LSTM grid ID): (1,42,1), (2,123,5), (3,2026,9), (4,31415,13), (4,27182,16). In each slot refit the fixed inner candidate, the selected LSTM outer model, and the inherited control inner and outer models. This totals 20 fresh fits and spans both lengths, both hidden sizes, every fold and every seed. In the first slot additionally refit the selected LSTM inner candidate if distinct, for at most 21 fits. Execute that slot end-to-end in a clean environment after synthetic smoke tests. Compare histories, scientific outputs and reload forecasts; exclude timers. Compare figure data and labels. These refits test deterministic regeneration using the same implementation. Escalate on concrete discrepancies.

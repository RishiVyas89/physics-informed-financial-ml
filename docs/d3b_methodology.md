# D3-B methodology and reproduction

The researcher approved the exact [D3 protocol](../python/deep_learning/d3_protocol.json) and the [bounded D3-A audit](d3_methodology.md). Its working-tree SHA-256 is 10257d5f1cfcbff60b63a08b0beb2fe36fd1c55849d19e9603afb21937d58499. The original candidate bytes serve as the freeze; approval is recorded separately. [Approval](../results/tables/deep_learning/d3_approval.json)

Use a checkout at the parent revision recorded in the protocol, with D3 source files overlaid. Maintain original working-tree newline conventions for the code fingerprint. Restore only the authorized development CSV and private development references from the D0–D3-A instructions. Preserve the original approvals, reference file checksums, D1 fold forecast files and the two locked environments. Keep all dated material, row-index mappings, SQLite records and fitted networks in licensed private storage. The last five development labels retain their archived reconstruction limitation.

## Original run and recovery

Use CPython 3.14.6, the D0 locked CPU packages and the D3-A thread settings. Each supervised training partition shares one scaler fitted on unique permitted predictor rows across both sequence lengths. Inner validation uses its training scaler. Outer models reinitialize with their own seed and refit their training scaler from the outer training partition. The target scale uses only supervised training labels. The scoring targets are used for evaluation after fitting. The control inherits the selected LSTM configuration and has separate seed-specific stopping epochs.

~~~powershell
$env:PYTHONHASHSEED='42'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$py='.\.venv-dl\Scripts\python.exe'
& $py python/deep_learning/verify_development.py
& $py python/deep_learning/verify_d3_design.py
& $py python/deep_learning/test_d3.py
& $py python/deep_learning/run_d3.py train
& $py python/deep_learning/run_d3.py audit
& $py python/deep_learning/evaluate_d3.py
~~~

Run each command only after its predecessor succeeds. To resume an interrupted original run, retain the private database and run the same train command under identical conditions. Each transaction stores a fit key, payload SHA-256, weights, scaler, losses and forecasts. Cached fits must pass the same stored-record checks as newly trained fits. Complete archives support verify mode for full reload without financial fitting.

For the isolated first audit slot, create a separate parent checkout under the ignored private/d3/clean-checkout directory, overlay the same sequence and D3 scripts, and use an independently provisioned environment with the exact package inventory. Restore the development snapshot and four D1 forecast tables. Run verify_d3_design.py and test_d3.py. Copy the completed SQLite database into the checkout's corresponding private/d3 directory. Run run_d3.py clean using that separate interpreter and the same thread settings. This retests the fixed and selected first-slot fits while obtaining all remaining candidates' scores from verified archive records. The D0–D1 replay environment passed synthetic checks, but its direct-URL PyTorch installation produced a different pip freeze record. The D3 guard rejected it before any financial replay. For this audit a fresh isolated virtual environment was provisioned offline from the pinned cached wheels, selecting by exact package version with --no-index and --find-links. The PyTorch wheel matched the official hash in requirements-dl.txt. This reproduced the original freeze representation. Both historical environments were preserved. Storing the isolated checkout at that path lets the final auditor read its replay record.

Back in the main worktree, run report_d3.py and audit_d3.py with the same interpreter and environment. Review scientific outputs, selected epochs, aligned forecasts and independent checks. Timing and figure metadata can vary. See the [results](../results/tables/deep_learning/d3_results.md), [audit](../results/tables/deep_learning/d3_audit.md) and [reproducibility manifest](../results/tables/deep_learning/d3_reproducibility.json).

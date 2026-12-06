# D2 controlled feature ablations

The frozen reference is 52658e58b0ec1fce95cd793d3ca42394d119656d. The [D2 protocol](../results/tables/deep_learning/d2_protocol.json) binds the dataset, ordered X1–X10 feature manifest, D1 protocol, seeds and private references before financial fitting. The D0 [environment and restoration instructions](deep_learning_methodology.md) apply. D2 additionally needs the four original D1 fold forecast CSVs and selected-parameter JSON files under results/tables/deep_learning/private/d1. Restore the exact accepted files and verify their hashes against the frozen protocol. The D1 tuning/refitting recipe reproduces their scientific contents. CSV timing columns, where present in other D1 outputs, are machine-dependent.

D2 uses the frozen development-only loader and four folds. It retains the original session positions. All feature groups share the same complete-case sample. No original test observations enter D2. The terminal five target values retain the D0 provenance constraint. The reference-level verify_development script checks Ridge and the private XGBoost forecasts, and the D2 runner checks M1 targets and dates against each outer block. Compare all ten feature sets with the matched Ridge and XGBoost archives descriptively.

The two candidate architectures keep the D1 hidden layers. The parametric totals for width d are 16d + 33 and 32d + 577. For each mutated input width, both architectures and all 16 candidates per seed and fold use the same deterministic optimizer, training-only scalers and stopping rules. The tuned policy selects by five-seed validation ensemble RMSE with the frozen ties. The controlled policy uses exact D1 hyperparameters and seed-specific epoch budgets. Parameter counts and initialization geometry vary with width. This comparison controls the training policy.

## Run and resume

From the repository root in PowerShell, use the existing CPU environment.

```powershell
$env:PYTHONHASHSEED='42'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python='.\.venv-dl\Scripts\python.exe'
& $python python/deep_learning/verify_development.py
& $python python/deep_learning/test_d1.py
& $python python/deep_learning/test_d2.py
& $python -u python/deep_learning/run_d2.py
& $python -u python/deep_learning/run_d2.py --replay
& $python python/deep_learning/evaluate_d2.py
& $python python/deep_learning/report_d2.py
```

Run the commands in order and check each exit code. The SQLite database and lock file are under the existing ignored results/tables/deep_learning/private/d2 directory. Do not run multiple writers. Each completed fit is one SQLite transaction keyed by policy, feature set, fold, candidate and seed. The row stores original-unit forecasts, training history and, for outer models, model weights and scaler state. SQLite recovers or discards interrupted transactions, while the next invocation skips committed keys. A change in Python or package versions, fitting source, the recorded thread environment or an input hash stops the run. Resume on the same CPU and operating system for comparable determinism. Repeat the same command with the same inputs and environment to resume. Keep the database and private output files on authorized storage. The synthetic restart test exercises exact retrieval and duplicate avoidance after a fresh database connection. It also verifies rejection of a changed fingerprint.

The selected-fit replay independently refits the nine fold-1 winning inner configurations and both outer policies for seed 42 in a fresh process. The audit checks the other trial histories and forecasts directly. Inner RMSE and the tie-breaker use only validation observations. Final inference uses a separate Holm family of 108 tests and 81 pointwise paired-bootstrap intervals, conditional on fitted forecasts. The 140 extreme origins are selected retrospectively with outer-training cutoffs. Cross-family, seed, regime and controlled-policy comparisons are exploratory.


## Reproducing the integrated checkpoint

Use a separate local clone at the exact reference commit above. From the integrated revision, copy the four D2 Python files and frozen D2 protocol into their repository-relative paths in that clone. Leave tracked baseline files at their reference versions, including README.md. The runner requires that exact HEAD and an empty tracked diff. Historical hashes use working-tree bytes, so preserve the original newline conventions. Restore the authorized development snapshot and all twelve files named in the protocol reference_sha256 map. The two Ridge reference tables are already tracked. Verify both package inventories. On the audited Windows host the clone can use directory junctions named .venv and .venv-dl pointing to the corresponding verified environments. The evaluator invokes the original environment solely for its package inventory.

Start with an absent private/d2 directory for a full reproduction. For a restart, keep its database and rerun the same command. Compare fit keys, histories, forecasts, selected settings, seed-specific epochs, fitted weights and scaling parameters. Compare scientific table columns exactly. Fit timers and their sums vary by run, and PDF creation timestamps vary by render. Keep all private restores and generated databases on authorized local storage.

The earlier fresh-process audit covered nine winning inner fits and eighteen outer fits, all for fold 1 and seed 42. Its checks of the remaining 3,213 records used stored outputs. A complete same-implementation reproduction provides a separate check of deterministic regeneration. The 140 extreme origins were identified using subsequently observed targets. Their results are retrospective and descriptive.

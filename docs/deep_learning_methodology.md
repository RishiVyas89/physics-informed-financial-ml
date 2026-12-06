# Development-only neural forecasting protocol

## D0 scope and inputs

D0 runs synthetic tensor, MLP and LSTM probes. Financial observations are used solely for input and fold verification. The canonical input SHA-256 and frozen parent are recorded in the environment manifest. The loader preserves the original trading-session position before dropping unmatched rows. D1 will call the same loader and fold generator used by XGBoost. Every candidate uses the common 24-feature complete-case sample, with the eight ordered conventional inputs listed in the [D1 configuration](../python/deep_learning/d1_protocol.json).

The upstream split builder places the five sessions after the final validation origin in a purge interval before the original test starts on 29 March 2023. The target covers sessions t+1 through t+5. Thus the 21 March origin uses the intervening sessions through 28 March. This terminal check relies on the frozen input, split construction and archived boundary dates. The last five future returns are outside the authorized development CSV and were not independently recomputed. The original test period was previously evaluated for Hurst alone in the physics phase. All repeated development comparisons are exploratory.

## Frozen D1 procedure

The JSON lists the full ordered Cartesian product. Architecture varies slowest, then learning rate, then weight decay, then dropout. The two dense networks have 161 and 833 trainable scalars including biases. Each hidden linear layer is followed by ReLU and, where enabled, dropout. The final biased scalar head is linear. Use PyTorch Linear default initialization in input-to-output order. Use AdamW on all parameters including biases with constant learning rate, no schedule, clipping or warm-up, and the explicit defaults in the configuration. Use standard minimizing AdamW with decoupled weight decay. Train on CPU in float32 without mixed precision. Use one inter-op and two intra-op threads.

In each fold, fit StandardScaler on the inner training rows alone. Divide the target by that partition's original-unit mean, retaining full precision for scale estimation. Cast transformed tensors to float32. Seed Python, NumPy and PyTorch separately at the start of each candidate-seed fit and enable deterministic operations. Use a separate seeded CPU generator to permute training indices once per epoch. Use one process, batches of 64, and retain the partial last batch. Use mean minibatch MSE, training mode for optimization and evaluation mode with disabled gradients for forecasts. Keep validation and scoring rows in chronological order.

After each completed epoch (1–200), restore original units and calculate float64 validation RMSE. Save independent checkpoint weights on strictly lower RMSE. Stop after 20 consecutive epochs without a strict improvement. Keep the earliest minimum for each seed. Score a candidate by the RMSE of the arithmetic mean of its five checkpoint forecasts, computed per validation origin in original units. Use the exact float64 score for comparison. Exact ties favor fewer trainable parameters, then lower grid ID. Never choose a seed by validation performance.

For the winning configuration in each fold, recompute both scales on all outer training observations. Reinitialize each seed and optimizer from scratch. Train exactly that seed's best inner epoch count. Forecast the full outer block once in evaluation mode. Average the five raw forecasts before applying the QLIKE floor. The design comprises 320 inner fits and 20 outer refits. The outer scoring rows contribute only to evaluation.

## Required D1 leakage and reproducibility tests

On synthetic dated inputs, perturb validation values and verify identical inner scaler means, variances, target means and first-epoch training weights. Alter outer scoring features and targets and require identical inner winners, best epochs, outer scalers and final weights. Include extreme shifted scoring rows to detect accidental global scaling. Assert target end positions precede the next evaluation origin at every split. Check that minibatch permutations contain exactly the permitted training positions each epoch, preserve scoring order and use the last partial batch. Reconstruct inverse-scaled RMSE, five-seed averages, exact ties, early stops and earliest-minimum checkpoint restoration from hand-checkable fixtures. Replay a full synthetic fold in fresh processes and check predictions and parameter digests. Test negative, zero and exactly-at-floor forecasts. Test missing-session and fold-boundary cases before inference.

## Evaluation

Use raw original-unit RMSE and MAE. Use variance QLIKE with ratio = realized volatility squared / max(forecast, 0.000001) squared and loss = ratio − log(ratio) − 1. Count negatives and values strictly below the floor independently for each seed and ensemble. Report individual pooled seed metrics and their mean, sample SD (ddof=1), minimum, maximum and range, alongside primary ensemble metrics. Seeds describe algorithmic variation; the paired statistical unit is the scoring origin.

Prespecify three comparisons of the conventional MLP ensemble against conventional Ridge, fixed X0 and tuned X1. Align dates, folds and targets exactly. Use squared error, absolute error and daily variance QLIKE loss differentials (ensemble minus reference). Use the session-aware Bartlett DM, Holm and paired block routines in python/validate_xgboost_physics.py. Correct all 36 tests together across three comparisons, three losses and HAC bandwidths 4, 10, 20 and 40. Bootstrap 5,000 paired replicates for each nominal length 5, 20 and 60 with seed 42. Preserve segment weights and split at missing trading sessions and fold boundaries. At length 60 the 52-session segment is carried intact. Intervals are pointwise, conditional on fitted forecasts. Keep the original XGBoost family of 228 tests separate.

Regime cutpoints are outer-training terciles of trailing RV22. The extreme subset uses the outer-training 95th percentile of realized target and is retrospective. Include fold sizes and observation counts with summaries. Restrict dated predictions, targets, memberships and diagnostics to results/tables/deep_learning/private/. Store fitted scalers and checkpoints under the already ignored results/models/deep_learning/. Aggregate reports belong under results/tables/deep_learning/. Preserve licensed snapshots privately.

## Recreating the D0 environment on Windows AMD64

From the repository root, use the research CPython 3.14.6 executable to create the separate environment, then install the locked distributions. requirements-dl.txt includes the original scientific requirements and pins the official cp314-cp314-win_amd64 CPU wheel by URL and SHA-256. The CPU index used for discovery and the initial installation was https://download.pytorch.org/whl/cpu. The distribution index for the scientific pins is https://pypi.org/simple.

```powershell
.\.venv\Scripts\python.exe -m venv .venv-dl
.\.venv-dl\Scripts\python.exe -m pip --isolated install --only-binary=:all: -r requirements-dl.txt
.\.venv-dl\Scripts\python.exe -m pip check
.\.venv-dl\Scripts\python.exe python/deep_learning/verify_environment.py
```

The initial install used the following two pip invocations after environment creation. The second command constrains resolution against every original pin.

```powershell
.\.venv-dl\Scripts\python.exe -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r requirements.txt
.\.venv-dl\Scripts\python.exe -m pip --isolated install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch==2.15.0+cpu --report .venv-dl/torch-install.json
```

The host-integrity check uses the pre-D0 inventory of this specific research machine. It includes historical environment packages beyond requirements.txt. For a separate machine, use the pinned DL environment and run verify_development.py and synthetic_smoke.py directly, keeping the original host evidence as provenance. Exact private development input and forecast references are prerequisites for the alignment check. The synthetic probe needs no financial files. The hardware JSON records measurements at D0 sampling time.

## Executing D1

Run from the repository root with the verified .venv-dl environment. The synthetic suite starts fresh child processes and exercises adversarial changes to validation and outer scoring data. Run it before any financial fits. The training entry point verifies the input hash and reference commit, then fits each configuration and seed sequentially. Use the same environment variables for the first run and the selected-fit replay.

```powershell
$env:PYTHONHASHSEED = '42'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = '.\.venv-dl\Scripts\python.exe'
& $python python/deep_learning/test_d1.py
if ($LASTEXITCODE -ne 0) { throw 'Synthetic checks failed' }
& $python python/deep_learning/run_d1.py
if ($LASTEXITCODE -ne 0) { throw 'D1 training failed' }
& $python python/deep_learning/run_d1.py --replay
if ($LASTEXITCODE -ne 0) { throw 'D1 replay failed' }
foreach ($script in @('evaluate_d1','plot_d1','report_d1')) {
    & $python "python/deep_learning/$script.py"
    if ($LASTEXITCODE -ne 0) { throw "D1 output stage failed $script" }
}
```

The replay independently refits the chosen candidate under each seed using the same implementing functions and reloads the archived outer models. The evaluation script independently reaggregates validation predictions, selects ranks, scores the forecasts and verifies HAC, Holm and bootstrap with separate numerical expressions. The representative curves use the first predefined seed (42) for the winner in each fold. Training curves contain origin-free epoch aggregates. Private outputs and models remain in the paths above. The report and figures derive from the aggregate tables. See the [D1 results](../results/tables/deep_learning/d1_results.md).

## Private inputs for a fresh integration checkout

Use a full-history checkout containing the proposed files and ancestor 23af122ffcfe1f206f67f8c0586fc31b39130f78. On Windows AMD64, create .venv-dl with CPython 3.14.6 (for example, `py -3.14 -m venv .venv-dl`; verify the patch version). Install requirements-dl.txt and run pip check as above. The original research .venv is needed only for the historical host inventory comparison. Use the portable D0 checks below on a clean checkout. Preserve the accepted d0_manifest.json and d1_reproducibility.json as evidence of the original runs. The latter records the source hashes at training time; the integration checkpoint records subsequent portability edits separately. Preserve the published D0 manifest when replaying that host-specific check, which writes fresh smoke timings.

Restore the licensed development snapshot to `data/processed/ml_dataset_v1_all_physics_dev.csv` and verify SHA-256 `7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29`. Restore the following four development-only forecast files byte-for-byte from authorized private storage. Paths are relative to `results/tables/xgboost/`.

| Required archive | Regeneration using the same pinned scientific libraries |
|---|---|
| xgb_fixed_predictions.csv | Run python/walk_forward_xgboost.py first |
| xgb_tuned_predictions.csv | Run python/tune_xgboost.py second |
| physics/predictions.csv | Run python/evaluate_xgboost_physics.py third. Retain its 36 saved boosters for diagnostics. |
| physics/fixed_predictions.csv | Run python/validate_xgboost_physics.py and then python/diagnose_xgboost_physics.py. The latter recreates the fixed forecasts. |

Use a separate scratch checkout for regeneration because those scripts also write aggregate XGBoost tables. Copy only the required forecasts into the D0–D1 checkout. The conventional Ridge reference comes from the tracked diffusion_combined/diffusion_walk_forward_predictions.csv under results/tables. Preserve the tracked Ridge tables and all historical files listed in original_environment.json. Run verify_development.py to check input hash, fold membership, all forecast dates and targets. Then run synthetic_smoke.py twice in fresh processes and the D1 commands above. Neither prior MLP checkpoints nor prior D1 predictions are inputs. Raw data, full-period inputs and the original test period are excluded. Keep private files subject to their existing licensing and access restrictions.

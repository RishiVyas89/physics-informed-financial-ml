# D3-B implementation audit

The frozen protocol SHA-256 was 10257d5f1cfcbff60b63a08b0beb2fe36fd1c55849d19e9603afb21937d58499. The parent, environment inventories, 52 historical hashes, 40 D2 approval entries and private reference checksums passed. The approved development snapshot and both independent context mappings matched. All 1,008 scoring origins were preserved. The original test period remained excluded.

## Training and archive validation

The private database has 380 unique, checksummed records: 320 LSTM inner, 20 LSTM outer, 20 control inner and 20 control outer. SQLite transactions and a Windows single-writer lock protect resume. The runner verifies the source, environment, maps and protocol fingerprint before accepting an archive. It validates record identity, payload hash, histories, step counts, stopping epochs, scaling state and checkpoint predictions before a cached record can be used.

The four fold rankings were independently recomputed for all 64 candidate-fold ensembles. Every inherited setting and outer epoch matched. An independent calculation checked means and scales over unique training windows. All 40 terminal checkpoints reproduced their archived raw forecasts. Historical reference dates, realized targets and fold memberships aligned; the MLP session positions also matched exactly.

The aggregate evaluator compared direct loss formulas with the historical metrics, dense Bartlett kernels with session-aware HAC, statsmodels Holm with the archived implementation, and direct paired block resamples with the prefix-sum implementation. All 48 tests and 36 intervals passed. The seed and regime statistics concern exploratory development performance.

## Prespecified replay

Exactly 21 fresh financial fits matched the approved slots. Fresh histories, seed-specific epochs, weights, scaling parameters and forecasts matched exactly. The first slot ran in a separate local checkout at the parent revision with the D3 sources overlaid, an independently installed locked CPU environment, regenerated context maps, and a successful fresh-process synthetic smoke test. The isolated checkout used the archived candidate records to reconstruct the full fold ranking. The additional fresh fits covered only the specified audit slots. Deterministic replay verifies reproducibility with the same implementation; the dense-kernel, resampling and selection checks provide separate mathematical validation.

## Runtime and memory

| Model | Partition | Summed fit seconds |
|---|---|---:|
| flat | inner | 14.80 |
| flat | outer | 9.19 |
| lstm | inner | 1409.37 |
| lstm | outer | 38.06 |

Original runner wall time was 1478.08 seconds. The main replay and isolated replay took 22.15 and 7.98 seconds respectively. Total runner time was 25.14 minutes. These times exclude setup, synthetic tests, reporting and independent statistical evaluation. Maximum observed runner process working set was 437.8 MiB. Windows peak working set measures one process and can vary across runs.

The earlier D0–D1 replay environment reported a direct-URL PyTorch receipt instead of the exact version-form inventory. The runner stopped before its first financial refit there. A newly created private audit environment installed the locked wheels offline, including the independently hash-verified CPU PyTorch wheel. Its exact inventory, pip check, synthetic checks and isolated replay passed. The initial offline wheel collection needed top-level wheel metadata and support for multi-tag pure-Python wheels. A rendering-script quoting error was caught at compile time and corrected before the final report. None of these operational corrections changed a financial fit or its selection.

Private database, forecasts, mappings, audit summaries, wheel cache, isolated environment and checkout remain under ignored storage. All tracked artifacts and both environment inventories were preserved. No D4 experiments were performed.

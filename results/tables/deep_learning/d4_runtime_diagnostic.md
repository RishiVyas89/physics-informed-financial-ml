# D4-B timing diagnostic

A read-only snapshot contained 564 complete fits. The original approval clock started at 15:43:32 IST on 8 December. Windows reported creation of the Python training process at 15:43:42 and the SQLite archive at 15:43:55. At the diagnostic snapshot about 25,388 seconds (7 h 03 min) had elapsed since process creation. The allowance began about ten seconds before that process, after initial specification review and baseline inspection. It includes elapsed implementation/setup after the approval timestamp, verification, waiting and reporting.

| Completed phase | Fits | Sum seconds | Mean seconds | Median seconds | Stopping epochs min / Q1 / median / Q3 / max |
|---|---:|---:|---:|---:|---|
| Inner | 524 | 25180.56 | 48.05 | 4.54 | 24 / 44 / 64 / 106 / 200 |
| Tuned outer | 30 | 128.90 | 4.30 | 3.95 | 4 / 16 / 31.5 / 46.75 / 195 |
| Controlled outer | 10 | 57.15 | 5.71 | 4.87 | 21 / 45.25 / 76 / 115.5 / 195 |

Across all completed fits, cumulative timers totaled 25,366.61 seconds. Mean and median were 44.98 and 4.50 seconds. The recorded fit timer covers preprocessing to tensors, optimization, validation and forecast generation. It excludes the subsequent reload check and database write. About 32 seconds of the approval-to-snapshot interval lay outside completed-fit timers, or about 22 seconds from process creation. This residual includes startup, any current unfinished fit and sampling uncertainty. The database appeared about 13 seconds after process creation. No separate persistence and verification timestamps were recorded; a reliable retrospective split is unavailable.

Windows Kernel-Power events 506 and 507 bracketed Modern Standby from 16:20:26 to 22:20:18 with a near-instant transition at 16:35:28. A subsequent sleep/resume sequence and Power-Troubleshooter event ended around 22:29:44. L1 fold 4, grid 9, seed 2026 took 21,595 seconds for 29 epochs; grid 10, seed 31415 recorded 562 seconds for 30 epochs. The next longest recorded fit took 18.24 seconds. Excluding the two interrupted-clock outliers gives 5.71 seconds per completed fit. The most recent 80 fits averaged 2.97 seconds and had a median of 0.0417 seconds per epoch.

At a separate live CPU sample the trainer had accrued about 6,242 CPU seconds. It gained about 10.7 CPU seconds across roughly five seconds of sampling, consistent with two active CPU threads. Windows reported 12% system CPU across 20 logical processors, about 4.4 GiB free physical memory, and a trainer working set near 126 MiB. Peak observed completed-fit working set was 426.5 MiB. These samples cannot establish sustained utilization or rule out occasional I/O stalls. The standby events and two long fit timers account for the main benchmark discrepancy.

At 564 completions, 1,216 original fits remained. Recent and outlier-excluded throughput implied about 60–116 minutes of additional awake original fitting. Allow approximately 1–2.5 hours awake including verification, audit and reporting; winners, augmented widths and stopping epochs can move this estimate. Further sleep extends calendar time. The revised allowance is 36 hours overall from the original approval timestamp. No scientific setting changed.

## Completed original training

The two training processes together ran for 30,333.72–30,364.22 seconds (8 h 25 min 34 s to 8 h 26 min 04 s). All 1,780 original fit timers summed to 30,278.90 seconds. Mean duration was 17.01 seconds and median duration was 3.78 seconds. The 55–85 seconds outside fit timers cover runner setup, reload verification, persistence and other orchestration together. Separate component timings were unavailable. The original deadline counted from the recorded approval, including subsequent setup and standby. Implementation before that timestamp was outside the clock.

| Phase | Fits | Stopping epoch min / Q1 / median / Q3 / max |
|---|---:|---|
| Inner | 1,600 | 24 / 36 / 51 / 76 / 200 |
| Tuned outer | 100 | 4 / 10 / 16 / 26.25 / 195 |
| Controlled outer | 80 | 4 / 15.25 / 36 / 66.5 / 195 |

The original worker exited normally at its recoverable budget boundary. Its 1,310 saved fit records passed checksum verification before the remaining 470 original fits ran. Remaining original training time is zero.

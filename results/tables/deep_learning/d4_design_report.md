# D4-A design checkpoint

**A matched conventional baseline is required.** The scoring population survives intact, but every training partition loses its earliest 19 supervised origins. D3 forecasts and selected settings remain historical references. The proposed tuned and controlled D4 comparisons must use the new L1. No financial fits or financial significance tests ran during this phase.

| Fold | Inner train, original → common | Inner validation | Outer train, original → common | Outer scoring |
|---|---:|---:|---:|---:|
| 1 | 1232 → 1213 | 252 | 1489 → 1470 | 252 |
| 2 | 1484 → 1465 | 252 | 1741 → 1722 | 252 |
| 3 | 1736 → 1717 | 252 | 1993 → 1974 | 252 |
| 4 | 1988 → 1969 | 252 | 2245 → 2226 | 252 |

In every training partition L1 supports all original origins at both lengths. Each of L2–L5 loses four at length 5 and nineteen at length 20 because required physics context is nonfinite. All validation and scoring windows pass at both lengths for every group. Neither insufficient snapshot history nor a missing exchange session excluded an origin. The 160-row eligibility table records individual and common counts and both unique context counts. The approved snapshot checksum, 2990 × 28 shape, 2502 matched labels, cutoff of 21 March 2023 and all eight five-session purges passed. The 1,008 historical D3 forecasts and matching Ridge, XGBoost and MLP archives aligned on dates, folds and exact realized targets. D3 session positions, published private forecast checksum and selection-table checksum also matched. [Eligibility](d4_eligibility.csv)

| Group | D2 | Width | Parameters, h=8 | Parameters, h=16 |
|---|---|---:|---:|---:|
| L1 conventional | M1 | 8 | 585 | 1681 |
| L2 Hurst | M2 | 12 | 713 | 1937 |
| L3 permutation entropy | M4 | 16 | 841 | 2193 |
| L4 diffusion | M6 | 12 | 713 | 1937 |
| L5 all physics | M10 | 24 | 1097 | 2705 |

Two fresh CPU processes reproduced the same synthetic forecast digest: 42bc6f41c815aaa2137a4baf781dab80254f14e1413f3b8d3efa6256aa3764da. Checks covered family-specific missing context, common membership, causal positions, conventional scaling across configurations, held-out perturbations, input widths, parameter counts, finite updates, inherited budgets, and reloading after closing and reopening a private fit database. The eight-feature adapter matched D3 predictions exactly. Synthetic HAC, Holm and bootstrap interfaces passed.

## Runtime and approval

The augmented benchmark used a Windows i7-12700H CPU, deterministic PyTorch, two intra-op threads, one inter-op thread, 252 synthetic validation windows, one warm-up epoch and three timed optimizer/validation epochs per cell. It covered widths 12/16/24 and all four length/hidden combinations at 1213 and 2226 training origins. For 24 features, length 20 and hidden 16 the median was 0.0479 s/epoch at the smaller partition and 0.1223 s/epoch at the larger. Maximum observed process working set was 456.1 MiB. [All timings](d4_synthetic_benchmark.csv)

Use linear interpolation of each cell's median by training size, with D3's existing conventional timings for width eight (a 19-origin extrapolation for the smallest inner partition). Sum all inner candidate/seed costs and bound outer costs using the cheapest and costliest measured architecture for each width. Validation-inclusive epoch costs approximate outer costs. With 40 inner and 20 outer epochs, 1,780 fits project to 76–78 minutes; at 100/60, 191–198 minutes; at the protocol cap of 200/200, 398–421 minutes. These conditional estimates exclude setup, database I/O, audit and reporting; they are not wall-time guarantees. If six hours is also the D4-B cap, a capped-epoch run could exceed it. Decide the time allowance or resumable stopping policy before financial fitting. The grid and seeds remain intact.

The proposed workload comprises 320 matched L1 inner fits, 20 L1 outer fits, 1,280 augmented inner fits, 80 tuned augmented outer fits and 80 controlled outer fits. Approve the common population, matched L1, workload and five-slot audit of 25–30 fresh fits before D4-B. The 48-test primary family and 36 pointwise intervals exclude the descriptive controlled policy and cross-family comparisons. The terminal five development targets retain the existing provenance limitation.

Local HEAD and live main matched 618ad6ca1a2e0ac9fc9fb2c99c5b0a750bfcf670. Both package inventories and dependency checks passed, as did the 52 historical file hashes and 39 D3 integration hashes. The public tables are aggregate-only. Private row-index maps are ignored. [Ordered features and audit slots](../../../docs/d4_methodology.md) · [Candidate protocol](../../../python/deep_learning/d4_protocol.json)

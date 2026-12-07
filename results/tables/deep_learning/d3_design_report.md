# D3-A design checkpoint

The parent commit and live main matched abbdb7ffa3710c5727641a2373cf21ed120fe163. The working tree retained all historical tracked contents, including the frozen D1 and D2 protocols. Both package inventories matched, both pip checks passed, and all 52 historical and 40 D2 approval hashes matched. The approved 2990 × 28 development snapshot matched SHA-256 7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29. The historical loader retained 1,946 train and 556 validation origins through 21 March 2023. Its aligned scoring references and the four D1 archives passed date and target checks. No financial models were trained or tested for predictive significance.

## Eligibility

The original, length-5, length-20 and intersection counts agree in every cell. All exclusion counts are zero. The complete table also records unique context counts separately by length and partition. [Eligibility CSV](d3_eligibility.csv)

| Fold | Inner train | Inner validation | Outer train | Outer scoring |
|---|---:|---:|---:|---:|
| 1 | 1232 | 252 | 1489 | 252 |
| 2 | 1484 | 252 | 1741 | 252 |
| 3 | 1736 | 252 | 1993 | 252 |
| 4 | 1988 | 252 | 2245 | 252 |

All 1,008 original scoring origins survive. Every snapshot date matches the reconstructed historical exchange calendar. Consecutive matched origins can still span missing matched rows. For example, fold 2 scoring uses 276 distinct length-20 context rows. All eight boundaries separate origins by six sessions, clearing the five-session target horizon. Private row-index maps are under the ignored private/d3 directory. Only aggregate counts appear here.

## Capacity and CPU cost

| Length | LSTM hidden | LSTM parameters | Flat hidden | Flat parameters | Flat minus LSTM |
|---:|---:|---:|---:|---:|---:|
| 5 | 8 | 585 | 14 | 589 | +4 |
| 5 | 16 | 1681 | 40 | 1681 | 0 |
| 20 | 8 | 585 | 4 | 649 | +64 |
| 20 | 16 | 1681 | 10 | 1621 | −60 |

The benchmark used Windows 11, Intel Core i7-12700H, 16 GB RAM, CPython 3.14.6 and PyTorch 2.15.0+cpu with oneDNN enabled, two intra-op threads, one inter-op thread and deterministic algorithms. NumPy 2.5.4, Pandas 3.0.6, scikit-learn 1.9.1 and SciPy 1.18.1 follow the D0 environment. Each cell trained on synthetic examples, scored 252 synthetic validation windows per epoch, discarded one warm-up epoch and timed three epochs. Times include optimizer updates, gradient checks and validation. Peak process working set reached 424.5 MiB across cells. The CSV reports all replicates, warm-up times and cumulative process peaks. [Benchmark CSV](d3_synthetic_benchmark.csv)

| Length / hidden | LSTM median s/epoch, 1232 / 2245 rows | Flat median s/epoch, 1232 / 2245 rows |
|---|---:|---:|
| 5 / 8 | .068 / .116 | .029 / .061 |
| 5 / 16 | .068 / .154 | .032 / .058 |
| 20 / 8 | .104 / .142 | .056 / .055 |
| 20 / 16 | .088 / .171 | .031 / .094 |

The shortest individual LSTM timed epoch was .066 s and the longest was .177 s. With three timings per cell these are coarse planning measurements. Interpolate median epoch costs linearly between the two measured sample sizes for each fold and architecture. Sum 20 inner fits per LSTM length/hidden combination per fold, plus five outer fits per fold at the cheapest or costliest winning combination. For the control, sum five inner and five outer fits per fold using the same inherited combination. Treat validation-inclusive epoch times as proxies for outer epoch costs.

| Assumed inner / outer epochs | 340 LSTM fits, minutes | 40 additional flat fits, minutes |
|---|---:|---:|
| 40 / 20 | 23.2–23.5 | 0.9–1.3 |
| 100 / 60 | 58.4–59.3 | 2.3–3.5 |
| 200 / 200, protocol maximum | 119.4–122.3 | 5.9–8.9 |

These are conditional compute estimates. Setup, persistence, reference verification, audit, OS contention and thermal variation add uncertainty. The 200-epoch row caps the epoch count; wall time can exceed its estimate. The measured costs support retaining the proposed search budget.

The decision for review is whether to approve the frozen-design candidate, common-context normalization, secondary inherited control and bounded audit schedule for D3-B. The full sequence and statistical specifications and fixed audit slots are in the [methodology](../../../docs/d3_methodology.md).

## Synthetic validation and implementation notes

Two fresh CPU interpreters reproduced the same synthetic training histories and prediction digest, b63918584ec6d2d7d9cde527248b9453dd80ec3928af0bdca7d4113afabbae1e. Both architectures learned a target constructed from the current and previous feature values and beat the training-mean predictor on held-out synthetic windows. The suite checked missing sessions and features, axis and flatten order, private label isolation, distinct-row scaling, strictly lowest stopping epochs, state and scaler reload, independent minibatch grouping, partial batches, fresh initialization, inherited epochs, tie ranking and the corrected statistical interfaces. It exercised the statistics on synthetic inputs only.

During development, the calendar check caught Good Friday in the synthetic weekday fixture. The learning fixture was enlarged from 159 to 639 supervised training samples after the smaller example failed the mean-baseline criterion. An exact future-perturbation test initially changed the batch shape as well, with a float32 difference of about 6e-8. The final test holds grouping fixed for exact causal invariance and tests grouping independently with numerical tolerance. The Windows benchmark memory probe required a pointer-width process handle. These changes concern synthetic validation and measurement.

The design verifier also recomputed conventional features and available five-session labels within the authorized snapshot. The final five labels remain subject to the historical provenance limitation. Zero financial fits or financial significance tests were run in D3-A.

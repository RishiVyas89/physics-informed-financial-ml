> **DRAFT: pending F7 plan approval.** Written before Researcher 1's 20:22 IST review of F6 (12 Dec 2026). It will be revised after F7 runs (see [F7_plan.md](F7_plan.md)).

# F7: finance-stream reproducibility report

## 1. Environments

| Item | Value |
|---|---|
| OS | Windows 11 (x64) |
| Python | CPython 3.13.3 in `.venv-finance` (Researcher 1's ML environments `.venv` and `.venv-dl` are unchanged) |
| Packages | arch 9.0.0, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, statsmodels 0.15.0, scikit-learn 1.9.1, xgboost 3.4.1 (used only so the audited fold code can be imported), wrapt 2.5.0; the full pin list is in [requirements-finance.txt](../../requirements-finance.txt) |
| Recreate | `py -3.13 -m venv .venv-finance`, then `.venv-finance\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-finance.txt` |
| Mathematica | 13.0.1 kernel, `"C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script <file>.wl`. Wolfram 14.2 / wolframscript is installed but not activated, and was not used |

Pinned versions match `.venv`, but the interpreter differs from Researcher 1's 3.14.6. Expect numerical agreement, not byte identity.

## 2. Data

- Only `data/processed/ml_dataset_v1_all_physics_dev.csv` is read, and its SHA-256 (`7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29`) is verified before parsing in every run script.
- Raw data, full-period datasets and holdout outputs were never opened. No data were redownloaded.

## 3. Execution order (all from the repository root)

```powershell
.\.venv-finance\Scripts\python.exe python/finance/test_f0_synthetic.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F0_synthetic_garch.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f0_mathematica.py
.\.venv\Scripts\python.exe python/finance/verify_f0_data.py
.\.venv-finance\Scripts\python.exe python/finance/f1_stylized_facts.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F1_stylized_facts.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f1.py
.\.venv-finance\Scripts\python.exe python/finance/test_f2_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/test_oi1_egarch.py
.\.venv-finance\Scripts\python.exe python/finance/run_f2.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F2_real_refit.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f2_real.py
.\.venv-finance\Scripts\python.exe python/finance/test_f3_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/run_f3.py
.\.venv-finance\Scripts\python.exe python/finance/test_f5_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/run_f5.py
.\.venv-finance\Scripts\python.exe python/finance/verify_f4_timing.py
.\.venv-finance\Scripts\python.exe python/finance/test_f4_synthetic.py
.\.venv-finance\Scripts\python.exe python/finance/run_f4.py
& "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F4_real_refit.wl
.\.venv-finance\Scripts\python.exe python/finance/compare_f4_mathematica.py
.\.venv-finance\Scripts\python.exe python/finance/run_f6.py
.\.venv-finance\Scripts\python.exe python/finance/build_synthesis_tables.py
```

Order of dependencies: F3 reads the private F2 ledger; F5 reads the F3 selection; F6 reads the F2–F5 ledgers. F2 Mathematica comparison scripts (`compare_f2.py`, `F2_conventional_models.wl`) are synthetic checks from F2 preparation.

## 4. Seeds and fixed numerical settings

| Use | Seed / setting |
|---|---|
| Secondary mapping Monte Carlo | 10,000 paths, `RandomState(20261211 + 100·fold + model_index)` |
| Block bootstrap (DM companions) | 5,000 replicates, seed 42, blocks 5/20/60, within folds |
| F1 bootstraps | 2,000 replicates (1,000 for features), seed 20261269 + block length |
| EGARCH multi-step | seeded simulator (CL-8, CL-9); 10,000 paths |
| F4 optimiser | SLSQP, ftol 1e-12, maxiter 2000, starts S1–S3, δ bound flag at 3 − 1e-4 |
| QLIKE floor | 1e-6 |
| HAC lags | 4, 10, 20, 40 |

## 5. Commits (branch `research/financial-econometrics`, parent `3963df4` on `main`)

`4bcf7e1` F0 · `ef2ad9b` F0 data verification · `b214e8c`, `afa5aea` F1 · `0188c38`, `29ded08` F2 preparation · `51202c1` OI-1 · `c888f04` D-A5 · `621d34b` protocol v1.0 and F2 · `f4d44b0` F3 · `0a7b287`, `44174c9` approvals · `e8fba42` F4 design · `9e023f4` F5 · `123a0e8` F3 review and F4 design v2 · `4e31ed7` F4 design v3 · `22a5aa4` F4 synthetic · `56abc38` F4 results · `dd31cc7` F6 plan · `3efcf40` F6 results. F7 is the next commit on this branch.

## 6. Checksums

- Data: §2.
- Tracked finance files: [finance_inventory.csv](../../results/tables/finance/finance_inventory.csv).
- Private ledgers: [F7_integration_inventory.md](F7_integration_inventory.md) §2.

## 7. Known reproducibility exceptions

- In fold 1, B4 reproduction check 1 is 1.02e-4, against a 1e-4 limit. This was accepted and not loosened.
- Mathematica's FindMinimum gave a warning on F4 fold 2 GX-D. The optimum still agrees with Python.
- Mathematica's Spearman tie handling differs from SciPy by up to 2.2e-5 (F1).

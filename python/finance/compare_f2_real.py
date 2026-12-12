"""Cross-check of the F2 development-fold run: Mathematica (F2_real_refit.wl) vs Python (run_f2.py).

    .venv-finance\\Scripts\\python.exe python/finance/compare_f2_real.py

Reads the private per-origin forecasts of both and writes only maximum gaps to
results/tables/finance/f2_real_crosscheck.json (no dates, no per-origin values).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"


def main():
    py = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))
    wl = json.loads((TAB / "f2_mathematica_real.json").read_text(encoding="utf-8"))
    pf = pd.read_csv(TAB / "private" / "f2_forecasts.csv")
    wf = json.loads((TAB / "private" / "f2_mathematica_forecasts.json").read_text(encoding="utf-8"))
    rows = []

    def cmp(name, gap, tol):
        ok = bool(gap <= tol)
        rows.append({"quantity": name, "max_gap": float(gap), "tolerance": tol, "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<66} gap {gap:.2e} (tol {tol:g})")

    def py_fc(window, k, m):
        return pf.loc[pf.fold == k, f"{m}|{window}|primary"].to_numpy()

    def rel(a, b):
        return float(np.max(np.abs(np.asarray(a) / np.asarray(b) - 1)))

    for m in ("B1_HV22", "B2_EWMA94"):
        cmp(f"{m} (no estimated parameters): forecasts, 4 x 252 origins, rel.",
            max(rel(wf[f"M|fold{k}|{m}"], py_fc("M", k, m)) for k in range(1, 5)), 1e-12)
    cmp("B2_EWMA94: log-likelihood on M (abs.)",
        max(abs(wl["fits"][f"M|fold{k}|B2_EWMA94"]["loglik"] - py["fits"][f"M|fold{k}|B2_EWMA94"]["loglik"]) for k in range(1, 5)), 1e-8)
    cmp("B4 (M): Mathematica log-likelihood at Python's parameters (abs.)",
        max(abs(wl["fits"][f"M|fold{k}|B4_GARCH11_N"]["loglik_at_python_params"] - py["fits"][f"M|fold{k}|B4_GARCH11_N"]["loglik"])
            for k in range(1, 5)), 1e-8)
    cmp("B4 (M): Mathematica forecasts with Python's parameters (rel.)",
        max(rel(wf[f"M|fold{k}|B4_GARCH11_N|python_params"], py_fc("M", k, "B4_GARCH11_N")) for k in range(1, 5)), 1e-12)
    for window, m in (("M", "B2b_EWMA_ML"), ("M", "B3_ARCH1_N"), ("M", "B4_GARCH11_N"), ("L", "B4_GARCH11_N")):
        par, ll, fcg = [], [], []
        for k in range(1, 5):
            key = f"{window}|fold{k}|{m}"
            pp, wp = py["fits"][key]["params_percent_scale"], wl["fits"][key]["params"]
            par.append(max(abs(wp[n] - pp[n]) / abs(pp[n]) for n in pp))
            ll.append(abs(wl["fits"][key]["loglik"] - py["fits"][key]["loglik"]))
            fcg.append(rel(wf[key], py_fc(window, k, m)))
        cmp(f"{m} ({window}): independent estimates, parameters (max rel.)", max(par), 1e-3)
        cmp(f"{m} ({window}): independent estimates, |log-likelihood difference|", max(ll), 1e-4)
        cmp(f"{m} ({window}): independent estimates, forecasts (max rel.)", max(fcg), 1e-3)
    ok = all(r["pass"] for r in rows)
    (TAB / "f2_real_crosscheck.json").write_text(json.dumps(
        {"pass": ok, "mathematica_version": wl["meta"]["mathematica_version"], "comparisons": rows}, indent=1), encoding="utf-8")
    print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} agree")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Cross-check the Mathematica F2 implementation against Python on the same synthetic series.

Run after test_f2_synthetic.py and mathematica/finance/F2_conventional_models.wl:
    .venv-finance\\Scripts\\python.exe python/finance/compare_f2.py

Three layers, each isolating a different part of the code:
  1. likelihood: Mathematica's log-likelihood evaluated at Python's (arch) parameters = Python's log-likelihood;
  2. filtering and forecasting: Mathematica's RV5 forecasts computed with Python's parameters = Python's forecasts
     at all 4 x 252 synthetic scoring origins;
  3. estimation: independent optimisers (arch SLSQP vs Mathematica FindMinimum) reach the same optimum,
     judged by parameters and by the maximised log-likelihood, and the resulting forecasts agree.
Synthetic data only. Writes results/tables/finance/f2_crosscheck.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"
MODELS = ("B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N")


def main():
    py = json.loads((TAB / "f2_python_synthetic.json").read_text(encoding="utf-8"))
    wl = json.loads((TAB / "f2_mathematica_synthetic.json").read_text(encoding="utf-8"))
    fc = pd.read_csv(TAB / "f2_python_synthetic_forecasts.csv")
    rows = []

    def cmp(name, gap, tol, **info):
        ok = bool(gap <= tol)
        rows.append({"quantity": name, "max_gap": float(gap), "tolerance": tol, "pass": ok, **info})
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<62} gap {gap:.2e} (tol {tol:g})")

    for m in MODELS:
        ll_same, fc_same, fc_own, par, ll_opt = [], [], [], [], []
        for k in range(1, 5):
            key = f"fold{k}_{m}"
            w, p = wl["results"][key], py["fits"][key]
            mine = fc.loc[(fc.fold == k) & (fc.model == m), "rv5"].to_numpy()
            fc_same.append(np.max(np.abs(np.array(w["rv5_python_params"]) / mine - 1)))
            fc_own.append(np.max(np.abs(np.array(w["rv5_own"]) / mine - 1)))
            if m == "B1_HV22":
                continue
            ll_same.append(abs(w["loglik_at_python_params"] - p["loglik"]))
            ll_opt.append(w["loglik"] - p["loglik"])       # > 0: Mathematica found a higher likelihood
            pp = p["params_percent_scale"]
            par.append(max(abs(w["params"][n] - pp[n]) / abs(pp[n]) for n in pp))
        cmp(f"{m}: forecasts with Python's parameters (1008 origins, rel.)", max(fc_same), 1e-12)
        if m == "B1_HV22":
            continue
        cmp(f"{m}: log-likelihood at Python's parameters (abs.)", max(ll_same), 1e-8)
        cmp(f"{m}: own estimates, parameters (max rel.)", max(par), 1e-3, per_fold=par)
        cmp(f"{m}: own estimates, |loglik difference| (abs.)", max(abs(v) for v in ll_opt), 1e-4,
            mathematica_minus_python=ll_opt)
        cmp(f"{m}: own estimates, forecasts (max rel.)", max(fc_own), 1e-3)
    ok = all(r["pass"] for r in rows)
    out = {"pass": ok, "mathematica_version": wl["meta"]["mathematica_version"],
           "mathematica_checks_passed": sum(c["pass"] for c in wl["checks"].values()),
           "mathematica_checks_total": len(wl["checks"]), "data": "synthetic only", "comparisons": rows}
    (TAB / "f2_crosscheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} agree")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

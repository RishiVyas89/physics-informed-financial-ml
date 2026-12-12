"""Compare the Mathematica F4 refit (mathematica/finance/F4_real_refit.wl) with run_f4.py.

Writes results/tables/finance/f4_crosscheck.json (aggregate only).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"

py = json.loads((TAB / "f4_results.json").read_text(encoding="utf-8"))
mm = json.loads((TAB / "f4_mathematica_real.json").read_text(encoding="utf-8"))["fits"]
mf = json.loads((PRIVATE / "f4_mathematica_forecasts.json").read_text(encoding="utf-8"))
pf = pd.read_csv(PRIVATE / "f4_forecasts.csv", float_precision="round_trip")

rows = []
for key, m in mm.items():
    fold, arm = key.split("|")
    k = int(fold[4:])
    p = py["fits"][key]
    th_py = np.array([p["omega"], p["alpha"], p["beta"], *p["delta"]])
    th_mm = np.array(m["theta"])
    prim = pf.loc[pf.fold == k, f"{arm}|primary"].to_numpy()
    f_mm = np.array(mf[f"{key}|mathematica_params"])
    f_py = np.array(mf[f"{key}|python_params"])
    rows.append({"fit": key,
                 "param_max_rel_diff": float(np.max(np.abs(th_mm / th_py - 1))),
                 "delta_abs_diff": float(abs(th_mm[3] - th_py[3])),
                 "mathematica_loglik_minus_python": float(m["loglik"] - p["loglik"]),
                 "loglik_at_python_theta_abs_diff": float(abs(m["loglik_at_python_theta"] - p["loglik"])),
                 "standardisation_mean_rel_diff": float(abs(m["mean"] / m["python_mean"] - 1)),
                 "standardisation_sd_rel_diff": float(abs(m["sd"] / m["python_sd"] - 1)),
                 "forecast_at_python_theta_max_rel_diff": float(np.max(np.abs(f_py / prim - 1))),
                 "forecast_at_own_theta_max_rel_diff": float(np.max(np.abs(f_mm / prim - 1)))})
worst = {c: max(r[c] for r in rows) for c in rows[0] if c != "fit"}
worst["mathematica_loglik_minus_python_min"] = min(r["mathematica_loglik_minus_python"] for r in rows)
summary = {"n_fits": len(rows),
           "recursion_and_alignment_agree": worst["loglik_at_python_theta_abs_diff"] < 1e-8
           and worst["forecast_at_python_theta_max_rel_diff"] < 1e-10 and worst["standardisation_sd_rel_diff"] < 1e-12,
           "optima_agree": abs(worst["mathematica_loglik_minus_python_min"]) < 1e-6 and worst["mathematica_loglik_minus_python"] < 1e-6,
           "worst": worst}
(TAB / "f4_crosscheck.json").write_text(json.dumps({"summary": summary, "fits": rows}, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))

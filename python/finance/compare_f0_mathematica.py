"""Cross-check Mathematica's synthetic GARCH(1,1) estimates against Python (synthetic data only).

Run after mathematica/finance/F0_synthetic_garch.wl:
    .venv-finance\\Scripts\\python.exe python/finance/compare_f0_mathematica.py

Fits the exported synthetic series with (i) the project's own QMLE using the same
start-value convention as the Mathematica own-likelihood fit (sample mean of eps^2),
(ii) the own QMLE with the arch convention, and (iii) arch itself, and compares
these with Mathematica's FindMinimum and EstimatedProcess estimates.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import garch_core as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"


def main():
    wl = json.loads((TAB / "f0_mathematica_synthetic.json").read_text(encoding="utf-8"))
    eps = pd.read_csv(TAB / "f0_mathematica_synthetic_series.csv")["eps"].to_numpy()
    wl_own = np.array(wl["checks"]["own_qmle_converged"]["estimate"])
    wl_est = np.array(wl["checks"]["estimatedprocess_garch11"]["estimate"])

    py_sample = gc.fit_garch_qmle(eps, init="sample")
    py_arch = gc.fit_garch_qmle(eps, init="arch")
    ar = arch_model(eps, mean="Zero", vol="GARCH", rescale=False).fit(disp="off")
    rows = {
        "mathematica_own_qmle_sample_init": wl_own,
        "mathematica_EstimatedProcess": wl_est,
        "python_own_qmle_sample_init": np.array([py_sample[k] for k in ("omega", "alpha", "beta")]),
        "python_own_qmle_arch_init": np.array([py_arch[k] for k in ("omega", "alpha", "beta")]),
        "python_arch_package": ar.params.to_numpy(),
    }
    table = pd.DataFrame(rows, index=["omega", "alpha", "beta"]).T
    table["persistence"] = table.alpha + table.beta
    print(table.to_string(float_format="%.7f"))

    # Same likelihood, same start-value convention -> must agree tightly.
    same = np.max(np.abs(wl_own - rows["python_own_qmle_sample_init"]))
    # Evaluate the Python likelihood at the Mathematica optimum (likelihood-surface agreement).
    nll_at_wl = gc.gaussian_nll(eps, gc.garch_variance(eps, *wl_own, float(np.mean(eps**2))))
    nll_gap = nll_at_wl - py_sample["nll"]
    builtin_gap = np.max(np.abs(wl_est - rows["python_own_qmle_sample_init"]))
    conv_gap = np.max(np.abs(rows["python_own_qmle_arch_init"] - rows["python_arch_package"]))
    init_gap = np.max(np.abs(rows["python_own_qmle_sample_init"] - rows["python_arch_package"]))
    checks = {
        "same_convention_wl_vs_python_max_abs": float(same),
        "nll_python_at_wl_optimum_minus_python_optimum": float(nll_gap),
        "EstimatedProcess_vs_python_sample_init_max_abs": float(builtin_gap),
        "python_own_arch_init_vs_arch_package_max_abs": float(conv_gap),
        "start_value_convention_effect_max_abs": float(init_gap),
    }
    ok = same < 1e-4 and abs(nll_gap) < 1e-5 and conv_gap < 1e-4 and builtin_gap < 1e-3
    for k, v in checks.items():
        print(f"{k:<52} {v:.3g}")
    print("CROSS-CHECK", "PASS" if ok else "FAIL")
    out = {"pass": bool(ok), "n": int(eps.size), "estimates": table.round(10).to_dict(orient="index"),
           "gaps": checks, "mathematica_version": wl["meta"]["mathematica_version"],
           "interpretation": ("Mathematica own-likelihood fit and Python own fit share the Gaussian likelihood and "
                              "sigma2_0 = mean(eps^2); arch uses sigma2_0 = omega + (alpha+beta)*backcast. "
                              "Differences between conventions are finite-sample start-value effects.")}
    (TAB / "f0_mathematica_python_crosscheck.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

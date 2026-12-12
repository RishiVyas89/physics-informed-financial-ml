"""OI-1: verification of the seeded EGARCH simulator (synthetic data only).

    .venv-finance\\Scripts\\python.exe python/finance/test_oi1_egarch.py

Writes results/tables/finance/oi1_egarch_simulation.json. Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from arch import arch_model
from scipy import integrate, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egarch_sim as es  # noqa: E402
import garch_core as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "tables" / "finance" / "oi1_egarch_simulation.json"
SEED = 20261211
P_ARCH = (0.0, 0.15, -0.08, 0.97)          # (omega, alpha, gamma, beta), arch centring, as in F0
NU = 6.0
NU_GED = 1.4
RESULTS, FAILURES = {}, []


def check(name, ok, **info):
    RESULTS[name] = {"pass": bool(ok), **{k: _plain(v) for k, v in info.items()}}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " + ", ".join(f"{k}={v}" for k, v in RESULTS[name].items()
                                                         if k != "pass"))
    if not ok:
        FAILURES.append(name)


def _plain(v):
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def model_params(dist, nu=None):
    """Protocol (model-centred) parameters equivalent to P_ARCH."""
    w, a, g, b = P_ARCH
    return (w - a * (np.sqrt(2 / np.pi) - es.e_abs_z(dist, nu)), a, g, b)


def main():
    lns2 = np.log(1.2)

    # ------------------------------------------------------------ 1. innovation conventions
    zt = es.draw(np.random.RandomState(SEED), "t", 4_000_000, NU)
    zn = es.draw(np.random.RandomState(SEED), "normal", 4_000_000)
    pdf_t = lambda x: stats.t.pdf(x / np.sqrt((NU - 2) / NU), NU) / np.sqrt((NU - 2) / NU)
    quad_t = 2 * integrate.quad(lambda x: x * pdf_t(x), 0, np.inf)[0]
    nu_g = 1.5
    lam = np.sqrt(2 ** (-2 / nu_g) * special.gamma(1 / nu_g) / special.gamma(3 / nu_g))
    pdf_g = lambda x: nu_g * np.exp(-0.5 * abs(x / lam) ** nu_g) / (lam * 2 ** (1 + 1 / nu_g) * special.gamma(1 / nu_g))
    var_g = 2 * integrate.quad(lambda x: x * x * pdf_g(x), 0, np.inf)[0]
    quad_g = 2 * integrate.quad(lambda x: x * pdf_g(x), 0, np.inf)[0]
    check("innovation_conventions",
          abs(zt.var() - 1) < 0.01 and abs(zn.var() - 1) < 0.005
          and abs(es.e_abs_z("t", NU) - quad_t) < 1e-9 and abs(np.abs(zt).mean() - quad_t) < 3e-3
          and abs(es.e_abs_z("normal") - np.sqrt(2 / np.pi)) < 1e-15
          and abs(var_g - 1) < 1e-9 and abs(es.e_abs_z("ged", nu_g) - quad_g) < 1e-9,
          t_sample_var=zt.var(), t_e_abs_formula=es.e_abs_z("t", NU), t_e_abs_quadrature=quad_t,
          t_e_abs_sample=np.abs(zt).mean(), normal_e_abs=es.e_abs_z("normal"),
          ged15_unit_variance=var_g, ged15_e_abs_formula=es.e_abs_z("ged", nu_g), ged15_e_abs_quadrature=quad_g,
          note="unit variance; E|z| formulas verified by quadrature; arch centres with sqrt(2/pi) for every law")

    # ------------------------------------------------------------ 2. reproducibility
    a1 = es.forecast_origins([lns2, lns2 + 0.1], model_params("normal"), "normal", fold=2, model_index=9)
    a2 = es.forecast_origins([lns2, lns2 + 0.1], model_params("normal"), "normal", fold=2, model_index=9)
    a3 = es.forecast_origins([lns2, lns2 + 0.1], model_params("normal"), "normal", fold=3, model_index=9)
    b1 = es.forecast_origins([lns2], model_params("ged", NU_GED), "ged", fold=2, model_index=10, nu=NU_GED)
    _ = np.random.random(1000)                      # global numpy state must not matter
    b2 = es.forecast_origins([lns2], model_params("ged", NU_GED), "ged", fold=2, model_index=10, nu=NU_GED)
    check("seeded_reproducibility",
          np.array_equal(a1["var_path"], a2["var_path"]) and np.array_equal(b1["expected_rv"], b2["expected_rv"])
          and not np.array_equal(a1["var_path"], a3["var_path"]),
          seeds={"fold2_A4": SEED + 200 + 9, "fold3_A4": SEED + 300 + 9, "fold2_A5_GED": SEED + 200 + 10})

    # The arch default (random_state) is not reproducible: documents OI-1.
    eps, _ = gc.simulate_egarch(5000, *P_ARCH, np.random.default_rng(SEED + 1))
    res_n = arch_model(eps, mean="Zero", vol="EGARCH", p=1, o=1, q=1, rescale=False).fix(list(P_ARCH))
    sums = [res_n.forecast(horizon=5, method="simulation", simulations=1000, reindex=False,
                           random_state=np.random.RandomState(SEED)).variance.to_numpy()[-1].sum() for _ in range(3)]
    check("arch_random_state_not_reproducible_documented", len(set(sums)) > 1, sums_same_seed=sums)

    # ------------------------------------------------------------ 3. cross-check against arch with a seeded rng
    cross = {}
    for dist, nu in (("normal", None), ("t", NU), ("ged", NU_GED)):
        params = list(P_ARCH) + ([nu] if nu else [])
        res = arch_model(eps, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist=dist,
                         rescale=False).fix(params)
        s2_next = res.forecast(horizon=1, reindex=False).variance.to_numpy()[-1, 0]
        rs_arch = es.rng_for(4, 9 if dist == "normal" else 10)
        f_arch = res.forecast(horizon=5, method="simulation", simulations=10_000, reindex=False,
                              rng=lambda size: es.draw(rs_arch, dist, size, nu))
        arch_path = f_arch.variance.to_numpy()[-1]
        arch_sims = f_arch.simulations.values[-1]                      # (paths, horizon) returns
        ours = es.forecast_origins([np.log(s2_next)], model_params(dist, nu), dist, fold=4,
                                   model_index=9 if dist == "normal" else 10, nu=nu)
        rs_own = es.rng_for(4, 9 if dist == "normal" else 10)
        own = es.forecast_origin(np.log(s2_next), model_params(dist, nu), dist, rs_own, nu)
        arch_rv = float(np.sqrt((arch_sims ** 2).sum(axis=1)).mean())
        cross[dist] = {"max_rel_var_path_gap": float(np.max(np.abs(ours["var_path"][0] / arch_path - 1))),
                       "rel_expected_rv_gap": abs(own["expected_rv"] / arch_rv - 1)}
    check("matches_arch_with_seeded_rng_normal_t_ged",
          all(v["max_rel_var_path_gap"] < 1e-12 and v["rel_expected_rv_gap"] < 1e-12 for v in cross.values()),
          detail=cross, note="model-centred omega mapped to arch's sqrt(2/pi) centring")

    # ------------------------------------------------------------ 4. Monte Carlo convergence
    w, a, g, b = model_params("normal")
    exact = es.gaussian_exact_var_path(lns2, w, a, g, b)
    conv = {}
    for paths in (10_000, 100_000, 1_000_000):
        o = es.forecast_origin(lns2, (w, a, g, b), "normal", np.random.RandomState(SEED + paths), paths=paths)
        conv[paths] = {"sum_var": o["sum_var"], "se": o["sum_var_se"], "exact": float(exact.sum()),
                       "z": (o["sum_var"] - exact.sum()) / o["sum_var_se"]}
    check("gaussian_mc_converges_to_exact", all(abs(v["z"]) < 4 for v in conv.values())
          and conv[1_000_000]["se"] < conv[10_000]["se"] / 8, detail=conv,
          note="exact E[s2] by the folded-normal moment generating function")

    # Finite target for both laws: E[ln s2[t+h]] = omega (1+..+beta^(h-2)) + beta^(h-1) ln s2[t+1] when |z| is
    # centred with its own E|z| (E[g(z)] = 0). This also confirms the centring convention.
    cen = {}
    for dist, nu in (("normal", None), ("t", NU), ("ged", NU_GED)):
        w, a, g, b = model_params(dist, nu)
        rs = np.random.RandomState(SEED + 5)
        z = es.draw(rs, dist, (1_000_000, 5), nu)
        s2, _ = es.simulate_paths(lns2, w - a * es.e_abs_z(dist, nu), a, g, b, z)
        ln = np.log(s2)
        target = np.array([w * sum(b ** k for k in range(h - 1)) + b ** (h - 1) * lns2 for h in range(1, 6)])
        zstat = (ln.mean(0) - target) / (ln.std(0, ddof=1) / np.sqrt(ln.shape[0]) + 1e-300)
        cen[dist] = {"max_abs_z_h2_to_h5": float(np.max(np.abs(zstat[1:])))}
    check("log_variance_mean_matches_theory_normal_t_ged", all(v["max_abs_z_h2_to_h5"] < 4 for v in cen.values()),
          detail=cen)

    # GED (A5 replacement): finite moments; Monte Carlo converges to the exact value (quadrature), incl. near nu = 1.
    ged = {}
    for nu_g in (1.05, NU_GED, 2.0):
        w, a, g, b = model_params("ged", nu_g)
        exact_g = es.exact_var_path(lns2, w, a, g, b, "ged", nu_g)
        rows = {}
        for paths in (10_000, 100_000, 1_000_000):
            o = es.forecast_origin(lns2, (w, a, g, b), "ged", np.random.RandomState(SEED + 77 + paths), nu_g,
                                   paths=paths)
            rows[paths] = {"sum_var": o["sum_var"], "se": o["sum_var_se"], "z": (o["sum_var"] - exact_g.sum()) / o["sum_var_se"]}
        ged[nu_g] = {"exact_sum": float(exact_g.sum()), "mc": rows}
    w, a, g, b = model_params("normal")
    gauss_vs_ged2 = abs(es.exact_var_path(lns2, *model_params("ged", 2.0), "ged", 2.0).sum()
                        - es.exact_var_path(lns2, w, a, g, b, "normal").sum())
    check("ged_mc_converges_to_exact", all(abs(r["z"]) < 4 for v in ged.values() for r in v["mc"].values())
          and gauss_vs_ged2 < 1e-8, detail=ged, ged_nu2_equals_gaussian_gap=gauss_vs_ged2,
          note="GED with nu = 2 is the Gaussian: exact paths agree")
    zg = es.draw(np.random.RandomState(SEED), "ged", 4_000_000, NU_GED)
    check("ged_draws_unit_variance_and_e_abs", abs(zg.var() - 1) < 0.01
          and abs(np.abs(zg).mean() - es.e_abs_z("ged", NU_GED)) < 3e-3,
          sample_var=zg.var(), sample_e_abs=np.abs(zg).mean(), e_abs=es.e_abs_z("ged", NU_GED))

    # Student-t: E[s2[t+h]] is infinite for h >= 2 (see docs/finance/egarch_t_moments.md). The simulated mean
    # is still finite and looks stable, which is the hazard: show it across seeds and path counts.
    w, a, g, b = model_params("t", NU)
    tstab = {}
    for paths in (10_000, 100_000, 1_000_000):
        vals = [es.forecast_origin(lns2, (w, a, g, b), "t", np.random.RandomState(SEED + 50 + i), NU,
                                   paths=paths)["sum_var"] for i in range(5)]
        tstab[paths] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    check("student_t_simulated_mean_reported", True, detail=tstab,
          note="finite sample means of an infinite expectation; not a convergence result")

    # Truncated expectation of the h = 2 factor exp(alpha|z| + gamma z) under the standardised t: grows without bound.
    def trunc(M):
        f = lambda x: np.exp(a * abs(x) + g * x) * pdf_t(x)
        return integrate.quad(f, -M, M, limit=2000, points=[0.0])[0]
    grid = [10, 50, 100, 200, 400]
    tr = {M: trunc(M) for M in grid}
    check("student_t_mgf_factor_diverges", all(tr[grid[i + 1]] > tr[grid[i]] for i in range(len(grid) - 1))
          and tr[400] > 1e6 * tr[10], truncated_E_exp_g_z=tr,
          note=f"alpha={a}, gamma={g}, nu={NU}: integral over |z|<M diverges as M grows")

    OUT.write_text(json.dumps({"meta": {"seed": SEED, "data": "synthetic only", "failures": FAILURES,
                                        "parameters_arch_centring": P_ARCH, "nu_t": NU, "nu_ged": NU_GED},
                               "checks": RESULTS}, indent=1, allow_nan=False), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAILURES)}/{len(RESULTS)} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

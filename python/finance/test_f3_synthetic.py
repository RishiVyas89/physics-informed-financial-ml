"""F3 synthetic validation (no market data). Run before any real-data F3 fit.

    .venv-finance\\Scripts\\python.exe python/finance/test_f3_synthetic.py

Writes results/tables/finance/f3_python_synthetic.json (strict JSON).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import egarch_sim as es  # noqa: E402
import f3_models as f3  # noqa: E402
import garch_core as gc  # noqa: E402

OUT = ROOT / "results" / "tables" / "finance" / "f3_python_synthetic.json"
SEED = 20261212
RESULTS, FAIL = [], []
EST, N = (1, 2500), 2900                   # estimation window and series length (position 0 unused, as in the snapshot)


def check(name, ok, **info):
    ok = bool(ok)
    RESULTS.append({"check": name, "pass": ok, **info})
    if not ok:
        FAIL.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " + ", ".join(f"{k}={v}" for k, v in info.items() if not isinstance(v, (list, dict))))


def simulate(model, n, rng, nu=None):
    """Synthetic series from each A model's own law (arch parameterisation), burn-in 1000."""
    true = {"A1_GARCH11_t": (0.02, 0.08, 0.0, 0.90), "A2_GJR111_N": (0.02, 0.03, 0.10, 0.90),
            "A3_GJR111_t": (0.02, 0.03, 0.10, 0.90), "A4_EGARCH111_N": (0.0, 0.15, -0.08, 0.97),
            "A5_EGARCH111_GED": (0.0, 0.15, -0.08, 0.97)}[model]
    nu = nu if nu is not None else {"A1_GARCH11_t": 6.0, "A3_GJR111_t": 6.0, "A5_EGARCH111_GED": 1.4}.get(model)
    d = f3.dist_of(model)
    rs = np.random.RandomState(int(rng.integers(2 ** 31)))
    z = es.draw(rs, d, n + 1000, nu)
    w, a, g, b = true
    x = np.empty(n + 1000)
    if f3.is_egarch(model):
        ls = w / (1 - b)
        for t in range(n + 1000):
            x[t] = np.exp(0.5 * ls) * z[t]
            ls = w + a * (abs(z[t]) - f3.SQRT2PI) + g * z[t] + b * ls
    else:
        s = w / (1 - a - g / 2 - b)
        for t in range(n + 1000):
            x[t] = np.sqrt(s) * z[t]
            s = w + (a + g * (x[t] < 0)) * x[t] ** 2 + b * s
    true_d = dict(zip(["omega", "alpha", "gamma", "beta"], true))
    if nu is not None:
        true_d["nu"] = nu
    return np.concatenate([[np.nan], x[1000:] / 100]), true_d


def main():
    rng = np.random.default_rng(SEED)
    series, fits = {}, {}
    for m in f3.A_MODELS:
        r, true = simulate(m, N, rng)
        f = f3.fit_model(m, r, EST)
        series[m], fits[m] = (r, true), f
        check(f"{m}_fit_ok", f.status == "ok", attempts=len(f.attempts))
        check(f"{m}_own_recursion_matches_arch", f.diagnostics["arch_cond_var_max_rel_gap"] < 1e-10,
              gap=f.diagnostics["arch_cond_var_max_rel_gap"])
        check(f"{m}_own_loglik_matches_arch", f.diagnostics["own_loglik_gap"] < 1e-8, gap=f.diagnostics["own_loglik_gap"])
        names = f3._names(m)
        true_vec = [true.get(k, 0.0) for k in names]
        ll_true = f3._model(100 * r[EST[0]:EST[1] + 1], m).fix(true_vec).loglikelihood
        check(f"{m}_optimum_beats_true_parameters", f.loglik >= ll_true - 1e-6, ll_hat=f.loglik, ll_true=ll_true)
        zs = []                                       # recovery over replications: z = (estimate - truth) / robust s.e.
        for rep in range(6):
            rr, _ = simulate(m, N, np.random.default_rng(SEED + 1000 + rep))
            g = f3.fit_model(m, rr, EST)
            gp = dict(g.params, omega=g.params.get("omega_arch", g.params["omega"]))
            zs.append([(gp[k] - true[k]) / g.robust_se[k] for k in names])
        zs = np.array(zs)
        check(f"{m}_parameter_recovery_6_replications", np.mean(np.abs(zs) > 2.5) <= 0.1 and np.all(np.abs(zs) < 4.5)
              and np.all(np.abs(zs.mean(axis=0)) < 1.5),
              mean_z={k: round(float(v), 2) for k, v in zip(names, zs.mean(axis=0))},
              max_abs_z=float(np.abs(zs).max()))

    origins = np.arange(EST[1] + 1, EST[1] + 253)

    # Analytic GARCH/GJR forecasts equal arch's forecasts from a fixed-parameter model on the extended series.
    for m in ("A1_GARCH11_t", "A2_GJR111_N", "A3_GJR111_t"):
        r, f = series[m][0], fits[m]
        fc = f3.forecast(f, r, origins, fold=1)
        x = 100 * r[EST[0]:origins[-1] + 1]
        res = f3._model(x, m).fix([f.params[k] for k in f3._names(m)])
        af = res.forecast(horizon=5, start=int(origins[0] - EST[0]), reindex=False).variance.to_numpy()
        gap = float(np.max(np.abs(fc["var_path"] * 1e4 / af - 1)))
        check(f"{m}_out_of_sample_forecasts_match_arch_fixed_model", gap < 1e-10, gap=gap)
        check(f"{m}_secondary_below_primary", np.all(fc["rv5_secondary"] < fc["rv5"]),
              mean_ratio=float(np.mean(fc["rv5_secondary"] / fc["rv5"])))

    # EGARCH: own seeded simulation equals arch's simulation fed the same draws; and matches exact moments.
    for m in ("A4_EGARCH111_N", "A5_EGARCH111_GED"):
        r, f = series[m][0], fits[m]
        fc = f3.forecast(f, r, origins, fold=2)
        nu = f.params.get("nu")
        rs = es.rng_for(2, f3.MODEL_INDEX[m])
        vals = [f.params["omega_arch"] if k == "omega" else f.params[k] for k in f3._names(m)]
        gaps = []
        for i, t in enumerate(origins[:3]):
            # data truncated at the origin, so arch forecasts exactly one origin and draws exactly once
            res = f3._model(100 * r[EST[0]:t + 1], m).fix(vals)
            sim = res.forecast(horizon=5, start=int(t - EST[0]), align="origin", reindex=False, method="simulation",
                               simulations=f3.SIM_PATHS, rng=lambda size: es.draw(rs, f3.dist_of(m), size, nu))
            gaps.append(float(np.max(np.abs(sim.variance.to_numpy()[0] / (fc["var_path"][i] * 1e4) - 1))))
        check(f"{m}_own_simulation_equals_arch_with_seeded_rng", max(gaps) < 1e-10, gap=max(gaps))
        nxt = f3.filter_next(f, r, int(origins[-1]))[origins - EST[0]]
        ex = f3.egarch_exact_path(f, np.log(nxt)).sum(axis=1) / 1e4
        zmc = (fc["var_path"].sum(axis=1) - ex) / fc["mc_se_sum_var"]
        check(f"{m}_simulated_expected_variance_matches_exact", np.max(np.abs(zmc)) < 4.5 and abs(zmc.mean()) < 0.3,
              max_abs_z=float(np.max(np.abs(zmc))), mean_z=float(zmc.mean()),
              max_rel=float(np.max(np.abs(fc["var_path"].sum(axis=1) / ex - 1))))
        again = f3.forecast(f, r, origins, fold=2)
        check(f"{m}_seeded_reproducible", np.array_equal(again["rv5"], fc["rv5"]) and
              np.array_equal(again["rv5_secondary"], fc["rv5_secondary"]))
        check(f"{m}_secondary_below_primary", np.all(fc["rv5_secondary"] < fc["rv5"]),
              mean_ratio=float(np.mean(fc["rv5_secondary"] / fc["rv5"])))

    # GED shape bound (R5): a heavier-than-Laplace law drives nu to the 1.05 bound; flagged, not failed.
    r, _ = simulate("A5_EGARCH111_GED", N, rng, nu=0.7)
    fb = f3.fit_model("A5_EGARCH111_GED", r, EST)
    check("ged_nu_lower_bound_1.05_enforced_and_flagged",
          fb.status == "ok" and fb.nu_at_bound and abs(fb.params["nu"] - 1.05) < 1e-4, nu=fb.params.get("nu"))
    check("ged_interior_nu_not_flagged", not fits["A5_EGARCH111_GED"].nu_at_bound, nu=fits["A5_EGARCH111_GED"].params["nu"])

    # No look-ahead and causal state updates.
    for m in ("A3_GJR111_t", "A5_EGARCH111_GED"):
        r, f = series[m][0], fits[m]
        base = f3.forecast(f, r, origins, fold=3)
        k = 100
        r2 = r.copy()
        r2[origins[k] + 1:] *= 3.0
        alt = f3.forecast(f, r2, origins, fold=3)
        check(f"{m}_no_look_ahead_forecasts", np.array_equal(alt["rv5"][:k + 1], base["rv5"][:k + 1])
              and not np.allclose(alt["rv5"][k + 2:], base["rv5"][k + 2:]))
        r3 = r.copy()
        r3[EST[1] + 1:] = 0.05
        f_alt = f3.fit_model(m, r3, EST)
        check(f"{m}_no_look_ahead_parameters", f_alt.params == f.params)
        r4 = r.copy()
        r4[origins[k]] = -0.08                                   # a crash at an origin (e.g. inside a purge gap)
        alt4 = f3.forecast(f, r4, origins, fold=3)
        check(f"{m}_state_updates_use_every_session", alt4["rv5"][k] > 1.2 * base["rv5"][k]
              and np.array_equal(alt4["rv5"][:k], base["rv5"][:k]))
        check(f"{m}_positive_finite_after_crash", np.all(np.isfinite(alt4["rv5"])) and np.all(alt4["rv5"] > 0))

    # Selection rule (decision 4; R2) and tie-breaking.
    ok = {m: "ok" for m in f3.A_MODELS}
    q = {"A1_GARCH11_t": 0.50, "A2_GJR111_N": 0.40, "A3_GJR111_t": 0.45, "A4_EGARCH111_N": 0.41, "A5_EGARCH111_GED": 0.39}
    check("select_lowest_qlike", f3.select(q, ok) == "A5_EGARCH111_GED")
    q_tie = dict(q, A3_GJR111_t=0.30, A4_EGARCH111_N=0.30, A5_EGARCH111_GED=0.30)
    check("tie_break_fewer_parameters", f3.select(q_tie, ok) == "A4_EGARCH111_N")
    q_tie2 = dict(q, A1_GARCH11_t=0.30, A2_GJR111_N=0.30)
    check("tie_break_lower_id", f3.select(q_tie2, ok) == "A1_GARCH11_t")
    check("failed_candidate_ineligible_R2", f3.select(q, dict(ok, A5_EGARCH111_GED="failed")) == "A2_GJR111_N")
    check("all_failed_selection_undefined_R2", f3.select(q, {m: "failed" for m in f3.A_MODELS}) is None)

    # Retry and failure rules (CL-7).
    def always_fail(model, sv):
        raise RuntimeError("synthetic failure")
    ff = f3.fit_model("A4_EGARCH111_N", series["A4_EGARCH111_N"][0], EST, fitter=always_fail)
    check("three_failed_starts_mark_failed_no_substitution", ff.status == "failed" and len(ff.attempts) == 3
          and not ff.params)
    try:
        f3.forecast(ff, series["A4_EGARCH111_N"][0], origins, fold=1)
        check("failed_model_refuses_to_forecast", False)
    except RuntimeError:
        check("failed_model_refuses_to_forecast", True)
    seen = []

    def first_fails(model, sv):
        seen.append(None if sv is None else sv.copy())
        res = model.fit(starting_values=sv, disp="off")
        if sv is None:
            class Wrap:
                def __getattr__(self, k):
                    return 1 if k == "convergence_flag" else getattr(res, k)
            return Wrap()
        return res
    x = 100 * series["A4_EGARCH111_N"][0][EST[0]:EST[1] + 1]
    fr = f3.fit_model("A4_EGARCH111_N", series["A4_EGARCH111_N"][0], EST, fitter=first_fails)
    sv = seen[1]
    check("retry_after_nonzero_flag_uses_CL7_start", fr.status == "ok" and len(fr.attempts) == 2
          and np.allclose(sv, [0.1 * np.log(np.mean(x * x)), 0.05, 0.0, 0.90]), start=[float(v) for v in sv])
    for m in ("A3_GJR111_t", "A5_EGARCH111_GED"):              # retry vectors are complete and accepted by arch
        xx = 100 * series[m][0][EST[0]:EST[1] + 1]
        am = f3._model(xx, m)
        sv2 = f3._retry_start(am, m, xx, 0.10, 0.80)
        res2 = am.fit(starting_values=sv2, disp="off")
        check(f"{m}_retry_start_vector_valid", sv2.size == f3.n_params(m) and int(res2.convergence_flag) == 0,
              start=[float(v) for v in sv2])

    # Student-t and GED innovation draws: unit variance (secondary mapping inputs).
    rs = np.random.RandomState(1)
    v_t, v_g = es.draw(rs, "t", 2_000_000, 6.0).var(), es.draw(rs, "ged", 2_000_000, 1.3).var()
    check("t_and_ged_draws_unit_variance", abs(v_t - 1) < 0.02 and abs(v_g - 1) < 0.01, var_t=float(v_t), var_ged=float(v_g))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": {"seed": SEED, "content": "synthetic data only", "failures": FAIL},
                               "checks": RESULTS}, indent=1, allow_nan=False, default=float), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAIL)}/{len(RESULTS)} checks passed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

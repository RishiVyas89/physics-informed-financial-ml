"""F5 synthetic validation (no market data). Run before any real-data VaR/ES scoring.

    .venv-finance\\Scripts\\python.exe python/finance/test_f5_synthetic.py

Writes results/tables/finance/f5_python_synthetic.json (strict JSON).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import f5_risk as fr  # noqa: E402

OUT = ROOT / "results" / "tables" / "finance" / "f5_python_synthetic.json"
SEED = 20261213
RESULTS, FAIL = [], []


def check(name, ok, **info):
    ok = bool(ok)
    RESULTS.append({"check": name, "pass": ok, **info})
    if not ok:
        FAIL.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " + ", ".join(f"{k}={v}" for k, v in info.items()))


def garch_t_path(n, rs, w=0.02, a=0.08, b=0.90, nu=6.0):
    """Returns (decimal) and their true one-step sigma (decimal) from GARCH(1,1)-t."""
    z = fr.draw(rs, "t", n + 500, nu)
    s2 = w / (1 - a - b)
    x, sig = np.empty(n + 500), np.empty(n + 500)
    for t in range(n + 500):
        sig[t] = math.sqrt(s2)
        x[t] = sig[t] * z[t]
        s2 = w + a * x[t] ** 2 + b * s2
    return x[500:] / 100, sig[500:] / 100


def main():
    rs = np.random.RandomState(SEED)

    # 1. Quantile and ES of each unit-variance law against large Monte Carlo samples.
    for dist, nu in (("normal", None), ("t", 5.0), ("t", 6.0), ("ged", 1.3), ("ged", 1.05)):
        z = fr.draw(rs, dist, 4_000_000, nu)
        for a in fr.LEVELS:
            q, e = fr.quantile_es(dist, a, nu)
            q_mc = np.quantile(z, a)
            e_mc = z[z > q].mean()
            check(f"quantile_es_{dist}_{nu}_{a}", abs(q / q_mc - 1) < 0.01 and abs(e / e_mc - 1) < 0.015,
                  q=q, q_mc=float(q_mc), es=e, es_mc=float(e_mc))
    q, e = fr.quantile_es("normal", 0.95)
    check("normal_95_closed_form", abs(q - 1.6448536269514722) < 1e-12 and abs(e - 2.0627128075074257) < 1e-12)
    q2, e2 = fr.quantile_es("ged", 0.99, 2.0)
    qn, en = fr.quantile_es("normal", 0.99)
    check("ged_nu2_equals_normal", abs(q2 - qn) < 1e-9 and abs(e2 - en) < 1e-7, gap_q=q2 - qn, gap_es=e2 - en)

    # 2. Historical simulation convention.
    r = np.concatenate([[np.nan], -np.arange(1, 601) / 1000.0])         # losses 0.001 .. 0.600 increasing in time
    var, es = fr.hs_var_es(r, [600], 0.95)
    check("hs_kth_largest_and_mean", abs(var[0] - 0.576) < 1e-12 and abs(es[0] - np.mean(np.arange(576, 601) / 1000)) < 1e-12,
          var=float(var[0]), es=float(es[0]))
    var99, _ = fr.hs_var_es(r, [600], 0.99)
    check("hs_99_k5", abs(var99[0] - 0.596) < 1e-12)
    v_a, _ = fr.hs_var_es(r, [550], 0.95)
    r3 = r.copy()
    r3[551:] = -5.0
    v_b, _ = fr.hs_var_es(r3, [550], 0.95)
    check("hs_no_look_ahead", v_a[0] == v_b[0])

    # 3. Kupiec and Christoffersen: size under i.i.d. hits, power under clustering, degenerate cases.
    n, reps = 1007, 4000
    folds = np.repeat([1, 2, 3, 4], [252, 252, 252, 251])
    positions = np.arange(n) + np.repeat([0, 10, 20, 30], [252, 252, 252, 251])    # gaps between folds
    for a in fr.LEVELS:
        rej_k = rej_c = rej_i = defined = 0
        for _ in range(reps):
            h = rs.random_sample(n) < 1 - a
            rej_k += fr.kupiec(h, a)["p_value"] < 0.05
            c = fr.christoffersen(h, positions, folds, a)
            if c["p_ind"] is not None:
                defined += 1
                rej_i += c["p_ind"] < 0.05
                rej_c += c["p_cc"] < 0.05
        check(f"kupiec_size_{a}", 0.02 < rej_k / reps < 0.08, rate=rej_k / reps)
        check(f"christoffersen_cc_size_{a}", 0.02 < rej_c / defined < 0.09, rate=rej_c / defined, defined=defined)
        # Recorded, not required: the asymptotic chi2(1) for LR_ind is poor with few exceedance pairs.
        RESULTS.append({"check": f"christoffersen_ind_asymptotic_size_{a}_recorded", "pass": True,
                        "rate": rej_i / defined, "note": "documented size distortion; Monte Carlo p-values reported"})
        print(f"[NOTE] asymptotic LR_ind rejection rate at {a}: {rej_i / defined:.4f}")
        rej_mc = 0
        for _ in range(300):
            h = rs.random_sample(n) < 1 - a
            rej_mc += (fr.christoffersen_mc(h, positions, folds, a, rs, reps=199)["p_ind_mc"] or 1.0) <= 0.05
        check(f"christoffersen_ind_monte_carlo_size_{a}", rej_mc / 300 < 0.08, rate=rej_mc / 300)
    rej = 0
    for _ in range(500):                         # Markov-clustered hits with the right unconditional rate
        h = np.zeros(n, bool)
        state = False
        for t in range(n):
            state = rs.random_sample() < (0.30 if state else 0.05 * (1 - 0.30) / 0.95)   # stationary rate 0.05
            h[t] = state
        rej += fr.christoffersen(h, positions, folds, 0.95)["p_ind"] < 0.05
    check("christoffersen_power_against_clustering", rej / 500 > 0.8, rate=rej / 500)
    h = np.zeros(n, bool)
    h[[251, 252]] = True                         # last of fold 1 and first of fold 2: not consecutive sessions
    tr = fr.transitions(h, positions, folds)
    check("no_transition_across_folds_or_gaps", tr[1, 1] == 0 and tr.sum() == n - 4, n11=int(tr[1, 1]), total=int(tr.sum()))
    h2 = np.zeros(n, bool)
    pos2 = positions.copy()
    pos2[100:] += 3                              # a purge-like gap inside fold 1
    h2[[99, 100]] = True
    check("no_transition_across_internal_gap", fr.transitions(h2, pos2, folds)[1, 1] == 0)
    k0 = fr.kupiec(np.zeros(n, bool), 0.99)
    c0 = fr.christoffersen(np.zeros(n, bool), positions, folds, 0.99)
    check("zero_exceedances_kupiec_defined_0log0", math.isfinite(k0["lr"]) and abs(k0["lr"] - (-2 * n * math.log(0.99))) < 1e-9,
          lr=k0["lr"])
    check("zero_exceedances_independence_not_defined", c0["lr_ind"] is None and c0["lr_cc"] is None)
    h_end = np.zeros(n, bool)
    h_end[[251, 503, 755, 1006]] = True          # every exceedance is the last session of a fold
    check("exceedances_without_successor_not_defined", fr.christoffersen(h_end, positions, folds, 0.95)["lr_ind"] is None)

    # 4. Scoring rules: pinball and FZ0 are minimised in expectation at the true VaR / (VaR, ES).
    x, sig = garch_t_path(200_000, rs)
    loss = -x
    for a in fr.LEVELS:
        v0, e0 = fr.parametric_var_es(sig, "t", a, 6.0)
        base_pb = fr.pinball(loss, v0, a).mean()
        base_fz = fr.fz0(loss, v0, e0, a).mean()
        worse_pb = min(fr.pinball(loss, v0 * k, a).mean() for k in (0.9, 1.1))
        worse_fz = min(fr.fz0(loss, v0 * k, e0 * k, a).mean() for k in (0.9, 1.1))
        vg, eg = fr.parametric_var_es(sig, "normal", a)
        check(f"pinball_minimised_at_truth_{a}", base_pb < worse_pb, base=float(base_pb), best_perturbed=float(worse_pb))
        check(f"fz0_minimised_at_truth_{a}", base_fz < worse_fz and base_fz < fr.fz0(loss, vg, eg, a).mean(),
              base=float(base_fz), best_perturbed=float(worse_fz))
        check(f"pinball_nonnegative_{a}", np.all(fr.pinball(loss, v0, a) >= 0))

    # 5. ES backtests: size under the true model, power against Gaussian ES on Student-t data.
    sims_rep = 150
    size_mf = size_z2 = pow_mf = pow_z2 = 0
    for rep in range(sims_rep):
        x, sig = garch_t_path(1007, rs)
        loss = -x
        a = 0.95                                  # size at the primary level, under the true model
        v, e = fr.parametric_var_es(sig, "t", a, 6.0)
        mf = fr.mcneil_frey(loss, v, e, sig, np.random.RandomState(rep), reps=2000)
        sampler = lambda r_, k: -sig[None, :] * fr.draw(r_, "t", (k, sig.size), 6.0)
        z2 = fr.z2_test(loss, v, e, a, sampler, np.random.RandomState(10_000 + rep), sims=1000)
        size_mf += mf["p_value"] is not None and mf["p_value"] < 0.05
        size_z2 += z2["p_value"] < 0.05
        a = 0.99                                  # power at 99%, where a Gaussian tail clearly understates t(6)
        vg, eg = fr.parametric_var_es(sig, "normal", a)
        mfg = fr.mcneil_frey(loss, vg, eg, sig, np.random.RandomState(rep), reps=2000)
        samp_g = lambda r_, k: -sig[None, :] * r_.standard_normal((k, sig.size))
        z2g = fr.z2_test(loss, vg, eg, a, samp_g, np.random.RandomState(20_000 + rep), sims=1000)
        pow_mf += mfg["p_value"] is not None and mfg["p_value"] < 0.05
        pow_z2 += z2g["p_value"] < 0.05
    check("mcneil_frey_size_true_model_95", size_mf / sims_rep < 0.10, rate=size_mf / sims_rep)
    check("z2_size_true_model_95", size_z2 / sims_rep < 0.10, rate=size_z2 / sims_rep)
    check("mcneil_frey_power_gaussian_es_on_t6_data_99", pow_mf / sims_rep > 0.3, rate=pow_mf / sims_rep)
    check("z2_power_gaussian_es_on_t6_data_99", pow_z2 / sims_rep > 0.5, rate=pow_z2 / sims_rep)
    x, sig = garch_t_path(1007, rs)
    v, e = fr.parametric_var_es(sig, "t", 0.95, 6.0)
    m1 = fr.mcneil_frey(-x, v, e, sig, np.random.RandomState(7), reps=2000)
    m2 = fr.mcneil_frey(-x, v, e, sig, np.random.RandomState(7), reps=2000)
    check("mcneil_frey_seeded_reproducible", m1 == m2)
    few = fr.mcneil_frey(np.array([1.0, 0.0, 0.0]), np.array([0.5, 1, 1]), np.array([0.8, 2, 2]), np.ones(3),
                         np.random.RandomState(1))
    check("mcneil_frey_fewer_than_two_exceedances_not_defined", few["p_value"] is None)
    z_true = np.mean([fr.acerbi_szekely_z2(-fr.draw(rs, "t", 1007, 6.0) * 0.01, *fr.parametric_var_es(np.full(1007, 0.01), "t", 0.95, 6.0), 0.95)
                      for _ in range(3000)])
    check("z2_mean_zero_under_model", abs(z_true) < 0.02, mean=float(z_true))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": {"seed": SEED, "content": "synthetic data only", "failures": FAIL},
                               "checks": RESULTS}, indent=1, allow_nan=False, default=float), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAIL)}/{len(RESULTS)} checks passed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

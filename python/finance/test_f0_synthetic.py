"""F0 synthetic smoke tests for the conditional-variance models (no market data).

Run from the repository root:
    .venv-finance\\Scripts\\python.exe python/finance/test_f0_synthetic.py

Every check uses simulated series only. A JSON summary is written to
results/tables/finance/f0_python_synthetic.json. Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
import statsmodels
import arch
from arch import arch_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import garch_core as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "tables" / "finance" / "f0_python_synthetic.json"
SEED = 20261211
RESULTS: dict = {}
FAILURES: list[str] = []


def check(name, ok, **info):
    RESULTS[name] = {"pass": bool(ok), **{k: _plain(v) for k, v in info.items()}}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " + ", ".join(f"{k}={_fmt(v)}" for k, v in info.items()))
    if not ok:
        FAILURES.append(name)


def _plain(v):
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def _fmt(v):
    v = _plain(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def origin_forecasts(eps, omega, alpha, gamma, beta, sigma2_0):
    """One-step forecasts sigma2_{t+1|t} for every origin t, from a single causal pass."""
    s2 = gc.gjr_variance(eps, omega, alpha, gamma, beta, sigma2_0)
    return omega + (alpha + gamma * (eps < 0)) * eps**2 + beta * s2


def main():
    rng = np.random.default_rng(SEED)
    w, a, b = 0.02, 0.08, 0.90          # percent-return scale, persistence 0.98
    eps, s2_true = gc.simulate_gjr(20000, w, a, 0.0, b, rng)

    # 1. Recurrence: own implementation vs arch with fixed parameters and the same start value.
    model = arch_model(eps, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    fixed = model.fix([w, a, b])
    own = gc.garch_variance(eps, w, a, b, gc.arch_start(w, a, 0.0, b, gc.backcast(eps)))
    diff = np.max(np.abs(own - fixed.conditional_volatility**2) / own)
    check("recurrence_matches_arch_fixed_params", diff < 1e-12, max_rel_diff=diff)
    check("loglik_matches_arch_fixed_params",
          abs(-gc.gaussian_nll(eps, own) - fixed.loglikelihood) < 1e-9 * abs(fixed.loglikelihood),
          own=-gc.gaussian_nll(eps, own), arch=fixed.loglikelihood)

    # 2. Positivity of simulated and filtered variances.
    check("positive_variance", bool(np.all(s2_true > 0) and np.all(own > 0)),
          min_true=s2_true.min(), min_filtered=own.min())

    # 3. Parameter recovery: own QMLE vs arch on one long path, then a Monte Carlo at fold size.
    res = model.fit(disp="off")
    mine = gc.fit_garch_qmle(eps, init="arch")
    gap = max(abs(mine["omega"] - res.params["omega"]), abs(mine["alpha"] - res.params["alpha[1]"]),
              abs(mine["beta"] - res.params["beta[1]"]))
    check("own_qmle_matches_arch_fit", gap < 2e-4 and mine["success"] and res.convergence_flag == 0,
          own=[mine["omega"], mine["alpha"], mine["beta"]], arch=res.params.to_numpy(), max_abs_gap=gap)
    zs = (res.params.to_numpy() - np.array([w, a, b])) / res.std_err.to_numpy()
    check("recovery_long_path_n20000", bool(np.all(np.abs(zs) < 3.5)), estimate=res.params.to_numpy(),
          robust_se=res.std_err.to_numpy(), z=zs)

    reps, n = 200, 1500                 # n ~ the first outer training window
    est, flags = [], 0
    for r in range(reps):
        e, _ = gc.simulate_gjr(n, w, a, 0.0, b, np.random.default_rng(SEED + 1 + r))
        f = arch_model(e, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        flags += f.convergence_flag != 0
        est.append(f.params.to_numpy())
    est = np.array(est)
    med, q05, q95 = np.median(est, 0), np.quantile(est, 0.05, 0), np.quantile(est, 0.95, 0)
    covered = bool(np.all((q05 <= [w, a, b]) & ([w, a, b] <= q95)))
    check("recovery_monte_carlo_n1500_r200", covered and flags == 0, true=[w, a, b], median=med,
          q05=q05, q95=q95, convergence_failures=flags,
          persistence_median=float(np.median(est[:, 1] + est[:, 2])),
          note="sampling spread at fold-size samples is wide; omega and beta strongly negatively correlated")

    # 4. Multi-step forecast: analytic recursion vs arch analytic vs Monte Carlo E[sum eps^2].
    fc = res.forecast(horizon=5, reindex=False).variance.to_numpy()[-1]
    pw, pa, pb = res.params.to_numpy()
    s_next = pw + pa * eps[-1] ** 2 + pb * res.conditional_volatility[-1] ** 2
    ana = gc.gjr_multistep(s_next, pw, pa, 0.0, pb, 5)
    check("multistep_matches_arch", np.allclose(fc, ana, rtol=1e-10, atol=0), arch=fc, own=ana)

    paths = 200_000
    prng = np.random.default_rng(SEED + 999)
    s = np.full(paths, s_next)
    cum = np.zeros(paths)
    for h in range(5):
        e = np.sqrt(s) * prng.standard_normal(paths)
        cum += e * e
        s = pw + pa * e * e + pb * s
    mc_mean, mc_se = cum.mean(), cum.std(ddof=1) / np.sqrt(paths)
    check("multistep_sum_matches_monte_carlo", abs(mc_mean - ana.sum()) < 4 * mc_se,
          analytic_sum=ana.sum(), mc_sum=mc_mean, mc_se=mc_se)

    # 5. Target-mapping distinction: sqrt(E sum) vs E sqrt(sum) (Jensen gap).
    e_rv = np.sqrt(cum).mean()
    check("jensen_gap_documented", e_rv < np.sqrt(ana.sum()), sqrt_expected_sum=np.sqrt(ana.sum()),
          expected_rv=e_rv, relative_gap=1 - e_rv / np.sqrt(ana.sum()))

    # 6. Long-horizon convergence to the unconditional variance.
    long = gc.gjr_multistep(s_next, pw, pa, 0.0, pb, 2000)
    unc = gc.unconditional_variance(pw, pa + pb)
    check("long_horizon_convergence", abs(long[-1] - unc) < 1e-8 * unc, h2000=long[-1], unconditional=unc)

    # 7. Shock response: excess variance decays by (alpha+beta) per step; half-life formula.
    unc = gc.unconditional_variance(w, a + b)   # true-parameter unconditional variance
    base = gc.gjr_multistep(unc, w, a, 0.0, b, 60)
    shocked = gc.gjr_multistep(unc + a * 25.0, w, a, 0.0, b, 60)   # 5-sigma-ish shock
    ratio = (shocked - unc)[1:] / (shocked - unc)[:-1]
    hl = gc.half_life(a + b)
    k = int(np.ceil(hl))
    check("shock_decay_and_half_life", np.allclose(ratio, a + b) and np.allclose(base, unc)
          and (shocked[k] - unc) <= 0.5 * (shocked[0] - unc) < (shocked[k - 1] - unc),
          decay_ratio=ratio[0], half_life_sessions=hl)

    # 8. No look-ahead: forecasts at origin t unchanged when every later return is altered.
    t0 = 12000
    f_full = origin_forecasts(eps, w, a, 0.0, b, 1.0)
    tampered = eps.copy()
    tampered[t0 + 1:] = rng.standard_normal(eps.size - t0 - 1) * 50
    f_tamp = origin_forecasts(tampered, w, a, 0.0, b, 1.0)
    f_trunc = origin_forecasts(eps[: t0 + 1], w, a, 0.0, b, 1.0)
    ok = np.array_equal(f_full[: t0 + 1], f_tamp[: t0 + 1]) and np.array_equal(f_full[: t0 + 1], f_trunc)
    check("no_lookahead_frozen_params", ok and not np.array_equal(f_full[t0 + 1:], f_tamp[t0 + 1:]),
          origin=t0)
    # arch's own filter must also be causal when evaluated on a truncated sample with a fixed start value.
    m_full = arch_model(eps, mean="Zero", vol="GARCH", rescale=False)
    m_trunc = arch_model(eps[: t0 + 1], mean="Zero", vol="GARCH", rescale=False)
    # Both samples share the first 75 returns, so arch's backcast (start value) is identical.
    cv_full = m_full.fix([w, a, b]).conditional_volatility
    cv_trunc = m_trunc.fix([w, a, b]).conditional_volatility
    check("arch_filter_causal", np.array_equal(cv_full[: t0 + 1], cv_trunc), origin=t0)

    # 9. Start-value sensitivity: effect of sigma2_0 decays at rate (alpha+beta)^t.
    lo = gc.garch_variance(eps, w, a, b, 0.1 * unc)
    hi = gc.garch_variance(eps, w, a, b, 10 * unc)
    rel = np.abs(hi - lo) / lo
    t_neg = int(np.argmax(rel < 1e-6))
    check("start_value_sensitivity", t_neg > 0 and t_neg < 1500, sessions_to_rel_gap_1e6=t_neg,
          rel_gap_at_250=rel[250], rel_gap_at_500=rel[500])

    # 10. ARCH(1) and EWMA as special cases of the same recursion.
    arch1 = arch_model(eps, mean="Zero", vol="ARCH", p=1, rescale=False).fix([0.5, 0.3])
    own1 = gc.gjr_variance(eps, 0.5, 0.3, 0.0, 0.0, gc.arch_start(0.5, 0.3, 0.0, 0.0, gc.backcast(eps)))
    check("arch1_matches_arch", np.allclose(own1, arch1.conditional_volatility**2, rtol=1e-12))
    ew = gc.ewma_variance(eps, 0.94, 1.0)
    manual = np.empty_like(ew)
    manual[0] = 1.0
    for t in range(1, eps.size):
        manual[t] = 0.94 * manual[t - 1] + 0.06 * eps[t - 1] ** 2
    check("ewma_recursion", np.allclose(ew, manual, rtol=1e-14))

    # 11. Student-t standardisation and GARCH-t recovery.
    zt = gc.std_t(np.random.default_rng(SEED + 5), 6.0, 2_000_000)
    check("std_t_unit_variance", abs(zt.var() - 1) < 0.01, sample_var=zt.var())
    et, _ = gc.simulate_gjr(20000, w, a, 0.0, b, np.random.default_rng(SEED + 6), nu=6.0)
    rt = arch_model(et, mean="Zero", vol="GARCH", dist="t", rescale=False).fit(disp="off")
    tw, ta, tb = rt.params.to_numpy()[:3]
    s0t = gc.arch_start(tw, ta, 0.0, tb, gc.backcast(et))
    own_t = gc.std_t_nll(et, gc.garch_variance(et, tw, ta, tb, s0t), rt.params["nu"])
    check("garch_t_recovery_and_loglik", abs(rt.params["nu"] - 6) < 1.0 and abs(-own_t - rt.loglikelihood) < 1e-9 *
          abs(rt.loglikelihood), estimate=rt.params.to_numpy(), own_loglik=-own_t, arch_loglik=rt.loglikelihood)

    # 12. GJR recovery and asymmetric multistep (E[I(z<0)z^2] = 1/2).
    g = (0.02, 0.03, 0.09, 0.90)
    eg, _ = gc.simulate_gjr(20000, *g, np.random.default_rng(SEED + 7))
    rg = arch_model(eg, mean="Zero", vol="GARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")
    zg = (rg.params.to_numpy() - np.array(g)) / rg.std_err.to_numpy()
    fg = rg.forecast(horizon=5, reindex=False).variance.to_numpy()[-1]
    gw, ga, gg, gb = rg.params.to_numpy()
    sn = gw + (ga + gg * (eg[-1] < 0)) * eg[-1] ** 2 + gb * rg.conditional_volatility[-1] ** 2
    check("gjr_recovery_and_multistep", bool(np.all(np.abs(zg) < 3.5)) and
          np.allclose(fg, gc.gjr_multistep(sn, gw, ga, gg, gb, 5), rtol=1e-10),
          estimate=rg.params.to_numpy(), z=zg)

    # 13. EGARCH recursion, recovery and simulation-forecast convergence.
    e_par = (0.0, 0.15, -0.08, 0.97)
    ee, _ = gc.simulate_egarch(20000, *e_par, np.random.default_rng(SEED + 8))
    em = arch_model(ee, mean="Zero", vol="EGARCH", p=1, o=1, q=1, rescale=False)
    efix = em.fix(list(e_par))
    own_e = gc.egarch_variance(ee, *e_par, efix.conditional_volatility[0] ** 2)
    check("egarch_recursion_matches_arch", np.allclose(own_e, efix.conditional_volatility**2, rtol=1e-10))
    re_ = em.fit(disp="off")
    ze = (re_.params.to_numpy() - np.array(e_par)) / re_.std_err.to_numpy()
    check("egarch_recovery", bool(np.all(np.abs(ze) < 3.5)), estimate=re_.params.to_numpy(), z=ze)
    sims = {}
    for npaths in (1000, 10000, 100000):
        f = re_.forecast(horizon=5, method="simulation", simulations=npaths, reindex=False,
                         random_state=np.random.RandomState(SEED + 9)).variance.to_numpy()[-1]
        sims[npaths] = f
    rel_err = np.abs(sims[10000].sum() / sims[100000].sum() - 1)
    # Independent Monte Carlo of E[sum eps^2] from the same terminal state with the own recursion.
    ew_, ea, eg_, eb = re_.params.to_numpy()
    ls = np.log(re_.conditional_volatility[-1] ** 2)
    z_last = ee[-1] / re_.conditional_volatility[-1]
    ls = np.full(400_000, ew_ + ea * (abs(z_last) - np.sqrt(2 / np.pi)) + eg_ * z_last + eb * ls)
    zr = np.random.default_rng(SEED + 10)
    total = np.zeros(ls.size)
    for _ in range(5):
        z = zr.standard_normal(ls.size)
        total += np.exp(ls) * z * z
        ls = ew_ + ea * (np.abs(z) - np.sqrt(2 / np.pi)) + eg_ * z + eb * ls
    own_se = total.std(ddof=1) / np.sqrt(total.size)
    check("egarch_simulation_forecast_convergence",
          rel_err < 0.01 and np.isclose(sims[1000][0], sims[100000][0])
          and abs(total.mean() - sims[100000].sum()) < 4 * np.hypot(own_se, total.std() / np.sqrt(100000)),
          sum_1k=sims[1000].sum(), sum_10k=sims[10000].sum(), sum_100k=sims[100000].sum(),
          own_mc_sum_400k=total.mean(), own_mc_se=own_se, rel_err_10k_vs_100k=rel_err,
          note="h=1 is deterministic; h>1 by simulation")

    # 14. Unit conversion: fitting percent returns then dividing variance by 1e4 equals decimal-scale forecast.
    dec = eps / 100
    fd = arch_model(dec, mean="Zero", vol="GARCH", rescale=False).fix([w / 1e4, a, b])
    check("percent_to_decimal_units", np.allclose(fd.conditional_volatility**2, fixed.conditional_volatility**2 / 1e4,
                                                  rtol=1e-12))

    meta = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "arch": arch.__version__, "seed": SEED,
            "data": "synthetic only", "failures": FAILURES}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "checks": RESULTS}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAILURES)}/{len(RESULTS)} checks passed -> {OUT.relative_to(ROOT)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

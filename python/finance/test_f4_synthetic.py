"""F4 synthetic validation (design section 9). No market data is read.

Run: .venv-finance/Scripts/python.exe python/finance/test_f4_synthetic.py
Writes results/tables/finance/f4_python_synthetic.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from arch import arch_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import garch_core as gc  # noqa: E402
import f2_models as fm  # noqa: E402
import f4_models as f4  # noqa: E402

OUT = ROOT / "results" / "tables" / "finance" / "f4_python_synthetic.json"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def simulate_gx(n, omega, alpha, beta, delta, z, rng, burn=500):
    """GARCH-X path; z (n + burn,) is the regressor for each variance date."""
    x = np.empty(n + burn)
    s2 = np.empty(n + burn)
    s2[0] = omega / (1 - alpha - beta)
    x[0] = np.sqrt(s2[0]) * rng.standard_normal()
    for t in range(1, n + burn):
        s2[t] = omega * np.exp(delta * z[t]) + alpha * x[t - 1] ** 2 + beta * s2[t - 1]
        x[t] = np.sqrt(s2[t]) * rng.standard_normal()
    return x[burn:], s2[burn:]


def ar1(n, rho, rng):
    z = np.empty(n)
    z[0] = rng.standard_normal() / np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        z[t] = rho * z[t - 1] + rng.standard_normal()
    return z * np.sqrt(1 - rho ** 2)          # unit stationary variance


def lag1_rolling_mean_abs(r, w):
    """A stand-in 'stored' physics feature with the snapshot's lag-1 convention: row p uses r[p-w .. p-1]."""
    out = np.full(len(r), np.nan)
    for p in range(w, len(r)):
        out[p] = np.mean(np.abs(r[p - w:p]))
    return out


def main():
    rng = np.random.default_rng(20261212)
    NONE = lambda n: np.zeros((n, 0))  # noqa: E731

    # ---- 1. recursion identities
    x, _ = gc.simulate_gjr(1500, 0.02, 0.08, 0.0, 0.90, rng)
    th = (0.02, 0.08, 0.90)
    bc = gc.backcast(x)
    s0 = f4.start_value(*th, bc)
    ref = gc.garch_variance(x, *th, gc.arch_start(th[0], th[1], 0.0, th[2], bc))
    got = f4.variance(x, NONE(len(x)), *th, np.zeros(0), s0)
    check("delta = 0 recursion equals garch_core (B4) bit for bit", np.array_equal(got, ref),
          f"max rel {np.max(np.abs(got / ref - 1)):.1e}")
    Z = ar1(len(x), 0.98, rng)[:, None]
    d = np.array([0.4])
    a1 = f4.variance(x, Z, *th, d, s0)
    a2 = f4.variance_loop(x, Z, *th, d, s0)
    check("filter recursion equals explicit loop (GARCH-X)", np.max(np.abs(a1 / a2 - 1)) < 1e-13,
          f"max rel {np.max(np.abs(a1 / a2 - 1)):.1e}")

    # ---- 2. B4 reproduction under identical initialisation and constraints (design section 8, checks 1-4)
    worst = {"param_rel": 0.0, "ll_fit": 0.0, "ll_at_arch": 0.0, "fc_rel": 0.0, "sec_equal": True}
    for rep in range(4):
        x, _ = gc.simulate_gjr(2000, 0.03, 0.09, 0.0, 0.89, np.random.default_rng(100 + rep))
        am = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off")
        pa = res.params.to_numpy()
        assert np.allclose(np.array(am.volatility.bounds(x)), np.array(f4.bounds_for(x, 0)))
        fit = f4.fit_gx("B4", x, NONE(len(x)), starts=[am.volatility.starting_values(x)])
        worst["param_rel"] = max(worst["param_rel"], float(np.max(np.abs(fit.theta / pa - 1))))
        worst["ll_fit"] = max(worst["ll_fit"], abs(fit.loglik - res.loglikelihood))
        worst["ll_at_arch"] = max(worst["ll_at_arch"], abs(f4.loglik_at(x, NONE(len(x)), pa) - res.loglikelihood))
        # forecasts and secondary mapping vs f2_models at the arch parameters
        r = np.r_[np.nan, x / 100, rng.standard_normal(300) * 0.01]       # position 0 unused, as in the snapshot
        est = (1, 2000)
        f2fit = fm.Fit(model="B4_GARCH11_N", est_window=est, status="ok",
                       params={"omega": pa[0], "alpha": pa[1], "beta": pa[2]},
                       sigma2_0=gc.arch_start(pa[0], pa[1], 0.0, pa[2], gc.backcast(x)))
        origins = np.arange(2010, 2290)
        o2 = fm.forecast(f2fit, r, origins, fold=3, secondary=True)
        gfit = f4.GXFit(name="B4", k=0, status="ok", omega=pa[0], alpha=pa[1], beta=pa[2],
                        sigma2_0=f4.start_value(*pa, gc.backcast(x)))
        xp = 100 * r[1:origins.max() + 1]
        o4 = f4.forecast(gfit, xp, np.zeros((len(xp) + 1, 0)), origins - 1)
        worst["fc_rel"] = max(worst["fc_rel"], float(np.max(np.abs(f4.rv5(o4["var_path"]) / o2["rv5"] - 1))))
        sec = f4.secondary_mapping(gfit, o4["sigma2_next"], o4["c"], 3, f4.MODEL_INDEX["B4_GARCH11_N"], paths=2000)
        sec2 = fm.secondary_mapping(f2fit, o4["sigma2_next"], 3, paths=2000)
        worst["sec_equal"] &= bool(np.array_equal(sec, sec2))
        worst["sigma2_0_equal"] = bool(gfit.sigma2_0 == f2fit.sigma2_0)
    check("check 1: delta = 0 fit from arch's start reproduces arch B4 params (<= 1e-4 rel)",
          worst["param_rel"] <= 1e-4, f"{worst['param_rel']:.1e}")
    check("check 1: ... and log-likelihood (<= 1e-6)", worst["ll_fit"] <= 1e-6, f"{worst['ll_fit']:.1e}")
    check("check 2: loglik at arch params equals arch's (<= 1e-8)", worst["ll_at_arch"] <= 1e-8, f"{worst['ll_at_arch']:.1e}")
    check("check 3: forecasts at arch params equal f2_models (<= 1e-12 rel)", worst["fc_rel"] <= 1e-12, f"{worst['fc_rel']:.1e}")
    check("check 4: secondary mapping equals f2_models exactly (same seed)", worst["sec_equal"])
    check("start value equals F2's sigma2_0 exactly", worst["sigma2_0_equal"])

    # ---- 3. delta recovery (persistent bounded feature), several replications
    true = (0.02, 0.07, 0.88, 0.5)
    est, ses, beats = [], [], []
    for rep in range(8):
        g = np.random.default_rng(300 + rep)
        z = np.tanh(ar1(2500 + 500, 0.99, g))
        z = (z - z.mean()) / z.std()
        x, _ = simulate_gx(2500, *true, z, g)
        Z = z[500:, None]
        am = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
        b4 = am.fit(disp="off")
        fit = f4.fit_gx("GX", x, Z, s1=b4.params.to_numpy(), b4_loglik=b4.loglikelihood)
        assert fit.status == "ok", fit.attempts
        est.append(fit.delta[0]); ses.append(fit.se["delta1"])
        beats.append(fit.loglik >= f4.loglik_at(x, Z, np.array(true)) - 1e-9)
    est = np.array(est)
    zstat = (est.mean() - true[3]) / (est.std(ddof=1) / np.sqrt(len(est)))
    check("delta recovered across 8 replications (|z| of mean < 3)", abs(zstat) < 3,
          f"mean {est.mean():.3f} vs {true[3]}, z = {zstat:.2f}")
    check("optimum log-likelihood >= truth's in every replication", all(beats))
    ratio = np.mean(ses) / est.std(ddof=1)
    check("sandwich SE agrees with replication spread (ratio in [0.5, 2])", 0.5 <= ratio <= 2, f"ratio {ratio:.2f}")

    # ---- 4. nested optimum and irrelevant regressor
    g = np.random.default_rng(401)
    x, _ = gc.simulate_gjr(2000, 0.02, 0.08, 0.0, 0.90, g)
    Z = ar1(2000, 0.5, g)[:, None]
    b4 = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    fit = f4.fit_gx("GX", x, Z, s1=b4.params.to_numpy(), b4_loglik=b4.loglikelihood)
    check("GX loglik >= B4 loglik (nested)", fit.status == "ok" and fit.loglik >= b4.loglikelihood - 1e-6,
          f"gain {fit.loglik - b4.loglikelihood:.2e}")
    lr = 2 * (fit.loglik - b4.loglikelihood)
    check("irrelevant regressor: LR statistic small (< 6.63)", lr < 6.63, f"LR {lr:.2f}")
    bad = f4.fit_gx("GX", x, Z, s1=b4.params.to_numpy(), b4_loglik=b4.loglikelihood + 10.0)
    check("nested-optimum check rejects every start when B4's loglik is not attained", bad.status == "failed"
          and all("nested" in (a["reason"] or "") for a in bad.attempts) and len(bad.attempts) == 3)

    # ---- 5. retry path
    starts = [np.array([np.nan, 0.05, 0.9, 0.0]), np.array([0.02, 0.05, 0.90, 0.0])]
    fit = f4.fit_gx("GX", x, Z, starts=starts)
    check("a failed start is followed by the next start", fit.status == "ok" and not fit.attempts[0]["success"]
          and len(fit.attempts) == 2)

    # ---- 6. delta bound flag
    g = np.random.default_rng(501)
    z = ar1(3000, 0.95, g); z = (z - z.mean()) / z.std()
    x, _ = simulate_gx(2500, 0.002, 0.05, 0.85, 4.0, np.clip(z, -1.2, 1.2), g)
    Z = np.clip(z, -1.2, 1.2)[500:, None]
    b4 = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    fit = f4.fit_gx("GX", x, Z, s1=b4.params.to_numpy(), b4_loglik=b4.loglikelihood)
    check("delta beyond the bound: estimate at 3 is flagged and SE undefined",
          fit.status == "ok" and fit.delta_at_bound == [True] and fit.se["delta1"] is None, f"delta {fit.delta}")

    # ---- 7. positivity and overflow guards
    x, _ = gc.simulate_gjr(500, 0.02, 0.08, 0.0, 0.90, np.random.default_rng(7))
    Zx = np.linspace(-16, 16, 500)[:, None]
    s2 = f4.variance(x, Zx, 0.02, 0.08, 0.9, np.array([-3.0]), 0.2)
    check("sigma2 positive and finite at |delta z| = 48", np.all(np.isfinite(s2)) and np.all(s2 > 0),
          f"min {s2.min():.2e}")
    chk = f4.numeric_checks(x, np.full((500, 1), 20.0), np.array([0.02, 0.08, 0.9, 3.0]), gc.backcast(x))
    check("overflow guard fires when |delta z| >= 50", not chk["exp_argument_below_50"])
    try:
        f4.standardise(np.ones(100), np.arange(80))
        ok = False
    except FloatingPointError:
        ok = True
    check("degenerate (constant) regressor is refused", ok)

    # ---- 8. causality of the forecast
    g = np.random.default_rng(801)
    xp = g.standard_normal(1200)
    Zp = ar1(1201, 0.95, g)[:, None]
    fit = f4.GXFit(name="GX", k=1, status="ok", omega=0.02, alpha=0.08, beta=0.9, delta=np.array([0.3]), sigma2_0=1.0)
    t = 1000
    o1 = f4.forecast(fit, xp, Zp, [t])
    xp2, Zp2 = xp.copy(), Zp.copy()
    xp2[t + 1:] = 50.0
    Zp2[t + 2:] = -9.0
    o2 = f4.forecast(fit, xp2, Zp2, [t])
    check("forecast at t unchanged when returns after t and regressors after t+1 change",
          np.array_equal(o1["var_path"], o2["var_path"]))
    Zp3 = Zp.copy(); Zp3[t + 1] += 1.0
    check("forecast at t does depend on the regressor for date t+1 (known at t)",
          not np.array_equal(o1["var_path"], f4.forecast(fit, xp, Zp3, [t])["var_path"]))

    # ---- 9. standardisation uses training entries only
    raw = g.standard_normal(500)
    tr = np.arange(1, 400)
    z1, m1, s1 = f4.standardise(raw, tr)
    raw2 = raw.copy(); raw2[400:] *= 100
    z2, m2, s2_ = f4.standardise(raw2, tr)
    check("standardisation moments ignore non-training entries", m1 == m2 and s1 == s2_
          and np.isclose(m1[0], raw[1:400].mean()) and np.isclose(s1[0], raw[1:400].std()))

    # ---- 10. timing rule on a lag-1 stored feature (design section 3.2)
    r = g.standard_normal(800) * 0.01
    w = 50
    stored = lag1_rolling_mean_abs(r, w)
    aligned = stored                    # convention A: value for sigma2_t is stored row t
    t = 600
    r2 = r.copy(); r2[t] += 0.5
    al2 = lag1_rolling_mean_abs(r2, w)
    check("aligned physics value for sigma2_t does not use r_t", aligned[t] == al2[t] and aligned[t + 1] != al2[t + 1])
    rv22 = np.array([np.sqrt(np.sum(r[p - 21:p + 1] ** 2)) if p >= 21 else np.nan for p in range(len(r))])
    rv22b = np.array([np.sqrt(np.sum(r2[p - 21:p + 1] ** 2)) if p >= 21 else np.nan for p in range(len(r))])
    check("aligned RV22 for sigma2_t (stored row t-1) does not use r_t", rv22[t - 1] == rv22b[t - 1]
          and rv22[t] != rv22b[t])

    # ---- 11. analytic frozen path equals Monte Carlo under a frozen regressor
    fit = f4.GXFit(name="GX", k=1, status="ok", omega=0.03, alpha=0.08, beta=0.9, delta=np.array([0.4]), sigma2_0=1.0)
    s_next, c = 1.7, 0.03 * np.exp(0.4 * 0.8)
    path = [s_next]
    for _ in range(4):
        path.append(c + 0.98 * path[-1])
    g = np.random.default_rng(1101)
    s = np.full(400_000, s_next); cum = np.zeros_like(s)
    for _ in range(5):
        e2 = s * g.standard_normal(s.size) ** 2
        cum += e2
        s = c + 0.08 * e2 + 0.9 * s
    zmc = (cum.mean() - sum(path)) / (cum.std() / np.sqrt(cum.size))
    check("analytic frozen-regressor path equals Monte Carlo E[sum r^2] (|z| < 3)", abs(zmc) < 3, f"z = {zmc:.2f}")
    o = f4.forecast(fit, np.zeros(10), np.r_[np.zeros(10), 0.8][:, None], [9])
    o_rev = f4.forecast(fit, np.zeros(10), np.r_[np.zeros(10), 0.8][:, None], [9], policy="revert")
    check("mean-reversion policy: h = 1 identical, h >= 2 uses omega",
          o["var_path"][0, 0] == o_rev["var_path"][0, 0]
          and np.isclose(o_rev["var_path"][0, 1], 0.03 + 0.98 * o_rev["var_path"][0, 0]))

    # ---- 12. exact AR(1) expectation formula (design section 4)
    g = np.random.default_rng(1201)
    rho, q, dl, z1 = 0.97, 0.05, 0.6, 0.7
    sims = np.full(1_000_000, z1)
    worst = 0.0
    for h in range(2, 6):
        sims = rho * sims + np.sqrt(q) * g.standard_normal(sims.size)
        mc = np.exp(dl * sims)
        zz = (mc.mean() - f4.ar1_exact_exp_mean(dl, z1, rho, q, h)) / (mc.std() / np.sqrt(mc.size))
        worst = max(worst, abs(zz))
    check("AR(1) exact E[exp(delta z_{t+h})] matches simulation, h = 2..5 (|z| < 3)", worst < 3, f"max |z| = {worst:.2f}")
    check("frozen approximation differs from the exact AR(1) expectation (Jensen and drift)",
          f4.ar1_exact_exp_mean(dl, z1, rho, q, 5) != np.exp(dl * z1))

    n_pass = sum(r["pass"] for r in RESULTS)
    print(f"\n{n_pass}/{len(RESULTS)} checks passed")
    OUT.write_text(json.dumps({"checks": RESULTS, "passed": n_pass, "total": len(RESULTS)}, indent=2), encoding="utf-8")
    return n_pass == len(RESULTS)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

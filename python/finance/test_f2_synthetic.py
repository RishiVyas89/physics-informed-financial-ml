"""F2 preparation: synthetic validation of the conventional volatility models (no market data).

Run from the repository root:
    .venv-finance\\Scripts\\python.exe python/finance/test_f2_synthetic.py

Every series here is simulated. The fold layout reuses only the structural session positions verified in F0
(first matched origin 483, purge rows 2429-2433, 2,990 sessions); no return, price or date is read.

Outputs (synthetic, safe to commit):
    results/tables/finance/f2_python_synthetic.json            checks and fitted-model summaries
    results/tables/finance/f2_synthetic_series.csv             synthetic decimal returns (input for Mathematica)
    results/tables/finance/f2_python_synthetic_forecasts.csv   per-origin synthetic forecasts (cross-check input)
"""
from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path

import arch
import numpy as np
import pandas as pd
import scipy
from arch import arch_model
from arch.univariate import EWMAVariance, ZeroMean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f2_models as fm  # noqa: E402
import garch_core as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"
SEED = 20261211
N_SESSIONS = 2990
MATCHED = np.r_[483:2429, 2434:2990]          # structural layout verified in F0 (2,502 matched rows)
TRUE = {"omega": 0.02, "alpha": 0.08, "beta": 0.90}      # percent scale, persistence 0.98
RESULTS: dict = {}
FAILURES: list = []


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
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None                      # strict JSON: undefined quantities are null
    return v


def _fmt(v):
    v = _plain(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v[:6]) + (", ..." if len(v) > 6 else "") + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in list(v.items())[:4]) + "}"
    return str(v)


def simulate_decimal(n, rng, omega=TRUE["omega"], alpha=TRUE["alpha"], beta=TRUE["beta"]):
    eps, s2 = gc.simulate_gjr(n, omega, alpha, 0.0, beta, rng)
    return eps / fm.UNIT, s2


def arch_reference_forecast(fit, r, t):
    """arch's own 5-step variance forecast (decimal^2) at origin t with frozen parameters,
    fitted on r[first .. t] so that arch's backcast equals the estimation window's backcast."""
    x = fm.UNIT * r[fit.est_window[0]:t + 1]
    if fit.model in ("B2_EWMA94", "B2b_EWMA_ML"):
        res = ZeroMean(x, volatility=EWMAVariance(lam=fit.params["lambda"]), rescale=False).fix([])
    else:
        am = arch_model(x, mean="Zero", vol="ARCH" if fit.model == "B3_ARCH1_N" else "GARCH", p=1,
                        q=0 if fit.model == "B3_ARCH1_N" else 1, rescale=False)
        res = am.fix(list(fit.params.values()))
    return res.forecast(horizon=5, reindex=False).variance.to_numpy()[-1] / fm.UNIT ** 2


def synthetic_matched_frame():
    """Matched-sample frame in the shape load_matched_data returns (Date, session_position), built on the
    structural layout verified in F0. The dates are synthetic placeholders (consecutive business days from
    an arbitrary origin) that only give the audited folds() its ordering assertions; no real date is used."""
    dates = pd.bdate_range("2000-01-03", periods=N_SESSIONS)
    return pd.DataFrame({"Date": dates[MATCHED], "session_position": MATCHED}).reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    r, s2_true = simulate_decimal(N_SESSIONS, rng)
    matched = synthetic_matched_frame()
    plan = fm.audited_fold_plan(matched)            # primary path: audited evaluate_xgboost_physics.folds

    # ---------------------------------------------------------------- 0. fold geometry
    expected_end = [1976, 2228, 2485, 2737]
    ok = [p["outer_estimation"][1] for p in plan] == expected_end
    ok &= [p["outer_train_rows"] for p in plan] == [1489, 1741, 1993, 2245]
    ok &= [p["inner_train_rows"] for p in plan] == [1232, 1484, 1736, 1988]
    ok &= all(p["scoring_origins"].size == 252 and p["scoring_origins"][0] == p["outer_estimation"][1] + 1
              for p in plan)
    ok &= sum(p["scoring_origins"].size for p in plan) == 1008 and plan[0]["P0"] == 483
    check("audited_folds_match_F0_verified_positions", ok, estimation_end=[p["outer_estimation"][1] for p in plan],
          inner_estimation_end=[p["inner_estimation"][1] for p in plan],
          scoring_first_last=[[int(p["scoring_origins"][0]), int(p["scoring_origins"][-1])] for p in plan])
    independent = fm.fold_plan(MATCHED)
    checked = fm.checked_fold_plan(matched)
    broken = [dict(p) for p in independent]
    broken[1] = {**broken[1], "validation_origins": broken[1]["validation_origins"] + 1}
    check("independent_fold_plan_agrees_with_audited_folds",
          fm.same_plan(plan, independent) and fm.same_plan(checked, plan) and not fm.same_plan(plan, broken),
          note="every key of every fold identical; a one-session shift in one fold is detected")
    # Agreement is not hard-wired to one layout: on a different gap pattern both paths still agree.
    shifted = matched.copy()
    shifted.loc[1600:, "session_position"] += 1
    try:
        guard = fm.same_plan(fm.checked_fold_plan(shifted), fm.fold_plan(shifted.session_position.to_numpy()))
    except AssertionError:
        guard = False
    check("checked_fold_plan_agrees_on_altered_layout", guard,
          note="extra one-session gap inserted after matched row 1600")

    # ---------------------------------------------------------------- fit every model in every outer fold
    fits = {(p["fold"], m): fm.fit_model(m, r, p["outer_estimation"]) for p in plan for m in fm.F2_MODELS}
    check("all_fits_converged", all(f.status in ("ok", "fixed") for f in fits.values()),
          attempts={f"{m}_fold{k}": len(f.attempts) for (k, m), f in fits.items() if f.attempts})

    # ---------------------------------------------------------------- 1. recurrence vs arch
    p1 = plan[0]
    x1 = fm.UNIT * r[p1["outer_estimation"][0]:p1["outer_estimation"][1] + 1]
    gaps = {}
    for m in ("B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N"):
        f = fits[(1, m)]
        w, a, b = fm.recursion_params(f)
        own = gc.garch_variance(x1, w, a, b, f.sigma2_0)
        if m.startswith("B2"):
            ref = ZeroMean(x1, volatility=EWMAVariance(lam=f.params["lambda"]), rescale=False).fix([])
        else:
            ref = arch_model(x1, mean="Zero", vol="ARCH" if m == "B3_ARCH1_N" else "GARCH", p=1,
                             q=0 if m == "B3_ARCH1_N" else 1, rescale=False).fix(list(f.params.values()))
        gaps[m] = [float(np.max(np.abs(own - ref.conditional_volatility ** 2) / own)),
                   abs(f.loglik - ref.loglikelihood)]
    check("recurrence_and_loglik_match_arch", all(g[0] < 1e-12 and g[1] < 1e-7 for g in gaps.values()),
          max_rel_variance_gap_and_loglik_gap=gaps)

    # ---------------------------------------------------------------- 2. positivity, including a crash
    crash = r.copy()
    crash[1500] = -0.20                                   # a -20% day inside every estimation window
    pos_ok, mins = True, {}
    for m in fm.F2_MODELS[1:]:
        for p in plan:
            for series in (r, crash):
                f = fm.fit_model(m, series, p["outer_estimation"])
                s2, s_next = fm.filter_variance(f, series, N_SESSIONS - 1)
                fc = fm.forecast(f, series, p["scoring_origins"])
                pos_ok &= bool(np.all(s2 > 0) and np.all(s_next > 0) and np.all(fc["var_path"] > 0))
                mins[m] = min(mins.get(m, np.inf), float(s2.min()))
    check("positive_variance_all_models_folds_with_crash", pos_ok, min_filtered_variance_percent2=mins)

    # ---------------------------------------------------------------- 3. parameter recovery
    reps = 200
    rec = {}
    for n in (1494, 2255):                                    # first and last outer M-window sizes
        est, flags, retries = [], 0, 0
        for i in range(reps):
            rr, _ = simulate_decimal(n, np.random.default_rng(SEED + 1000 + 10 * n + i))
            f = fm.fit_model("B4_GARCH11_N", rr, (0, n - 1))
            flags += f.status != "ok"
            retries += len(f.attempts) > 1
            if f.status == "ok":
                est.append([f.params["omega"], f.params["alpha"], f.params["beta"]])
        est = np.array(est)
        q05, q50, q95 = np.quantile(est, [0.05, 0.5, 0.95], axis=0)
        truth = np.array(list(TRUE.values()))
        rec[n] = {"median": q50, "q05": q05, "q95": q95, "failed": flags, "needed_retry": retries,
                  "covered": bool(np.all((q05 <= truth) & (truth <= q95))),
                  "median_persistence": float(np.median(est[:, 1] + est[:, 2]))}
    check("garch_recovery_fold_sizes_r200", all(v["covered"] and v["failed"] == 0 for v in rec.values()),
          n1494=rec[1494], n2255=rec[2255])

    arch_true = (0.5, 0.4)
    est = []
    for i in range(reps):
        eps, _ = gc.simulate_gjr(1494, arch_true[0], arch_true[1], 0.0, 0.0, np.random.default_rng(SEED + 5000 + i))
        f = fm.fit_model("B3_ARCH1_N", eps / fm.UNIT, (0, 1493))
        est.append([f.params["omega"], f.params["alpha"]] if f.status == "ok" else [np.nan, np.nan])
    est = np.array(est)
    q05, q50, q95 = np.nanquantile(est, [0.05, 0.5, 0.95], axis=0)
    check("arch1_recovery_n1494_r200", bool(np.all((q05 <= arch_true) & (arch_true <= q95)))
          and not np.isnan(est).any(), true=arch_true, median=q50, q05=q05, q95=q95)

    lam_true, lam_est = 0.94, []
    for i in range(100):
        g = np.random.default_rng(SEED + 7000 + i)
        z = g.standard_normal(2000)
        s, x = 1.0, np.empty(2000)
        for t in range(2000):
            x[t] = np.sqrt(s) * z[t]
            s = lam_true * s + (1 - lam_true) * x[t] ** 2
        lam_est.append(fm.fit_model("B2b_EWMA_ML", x / fm.UNIT, (0, 1999)).params["lambda"])
    q05, q50, q95 = np.quantile(lam_est, [0.05, 0.5, 0.95])
    check("ewma_lambda_recovery_n2000_r100", q05 <= lam_true <= q95, median=q50, q05=q05, q95=q95)

    # B2b own bounded QMLE vs arch's unconstrained EWMA estimate (interior optimum) and the bound flag.
    f = fits[(1, "B2b_EWMA_ML")]
    ar = ZeroMean(x1, volatility=EWMAVariance(lam=None), rescale=False).fit(disp="off")
    # Returns of almost constant magnitude (random sign, 5% size noise; fixed seed): a near-constant variance
    # is best, so the EWMA likelihood rises towards the 0.995 upper bound.
    g0 = np.random.default_rng(0)
    alt = np.sign(g0.standard_normal(2000)) * (1 + 0.05 * g0.standard_normal(2000))
    fb = fm.fit_model("B2b_EWMA_ML", alt / fm.UNIT, (0, 1999))
    check("ewma_ml_matches_arch_and_flags_bound",
          abs(f.params["lambda"] - ar.params["lam"]) < 1e-4 and not f.boundary
          and fb.boundary and fb.params["lambda"] == fm.LAMBDA_BOUNDS[1],
          own=f.params["lambda"], arch=float(ar.params["lam"]), constant_magnitude_series_lambda=fb.params["lambda"],
          interior_candidate=fb.attempts[0]["interior_candidate"],
          note="bounded search stops just inside 0.995; the endpoint has the higher likelihood, is taken exactly and flagged")

    # ---------------------------------------------------------------- 4. multistep forecasts and fold state
    per_origin, worst = {}, 0.0
    for m in fm.F2_MODELS[1:]:
        gap = 0.0
        for p in plan:
            f = fits[(p["fold"], m)]
            org = p["scoring_origins"]
            pick = np.unique(np.r_[org[[0, 1, 125, -2, -1]], org[(org >= 2434) & (org <= 2436)]])
            fc = fm.forecast(f, r, pick)
            ref = np.array([arch_reference_forecast(f, r, t) for t in pick])
            gap = max(gap, float(np.max(np.abs(fc["var_path"] - ref) / ref)))
        per_origin[m] = gap
        worst = max(worst, gap)
    check("per_origin_forecasts_match_arch_refit_free_filter", worst < 1e-10, max_rel_gap=per_origin,
          note="arch with frozen parameters on r[P0..t]; includes the first origins after the purge gap")

    f = fits[(4, "B4_GARCH11_N")]
    w, a, b = fm.recursion_params(f)
    t = int(plan[3]["scoring_origins"][100])
    fc = fm.forecast(f, r, [t])
    s_next = fc["var_path"][0, 0] * fm.UNIT ** 2
    mc_rng = np.random.default_rng(SEED + 11)
    s, cum = np.full(400_000, s_next), np.zeros(400_000)
    for _ in range(5):
        e2 = s * mc_rng.standard_normal(s.size) ** 2
        cum += e2
        s = w + a * e2 + b * s
    se = cum.std(ddof=1) / np.sqrt(cum.size)
    ana = fc["var_path"][0].sum() * fm.UNIT ** 2
    check("multistep_sum_matches_monte_carlo", abs(cum.mean() - ana) < 4 * se, analytic=ana, mc=cum.mean(), se=se)
    ew = fm.forecast(fits[(4, "B2_EWMA94")], r, [t])["var_path"][0]
    check("ewma_forecast_flat", np.all(ew == ew[0]), path=ew)

    # ---------------------------------------------------------------- 5. secondary mapping (Monte Carlo)
    sec = {}
    for m in fm.F2_MODELS[1:]:
        fit = fits[(4, m)]
        o = plan[3]["scoring_origins"][:20]
        f1 = fm.forecast(fit, r, o, fold=4, secondary=True)
        f2 = fm.forecast(fit, r, o, fold=4, secondary=True)
        f3 = fm.forecast(fit, r, o, fold=3, secondary=True)
        sec[m] = {"reproducible": bool(np.array_equal(f1["rv5_secondary"], f2["rv5_secondary"])),
                  "seed_changes_with_fold": bool(not np.array_equal(f1["rv5_secondary"], f3["rv5_secondary"])),
                  "mean_relative_gap_vs_primary": float(np.mean(1 - f1["rv5_secondary"] / f1["rv5"])),
                  "all_below_primary": bool(np.all(f1["rv5_secondary"] < f1["rv5"]))}
    check("secondary_mapping_seeded_and_below_primary",
          all(v["reproducible"] and v["seed_changes_with_fold"] and v["all_below_primary"] for v in sec.values()),
          detail=sec, note="Jensen: E sqrt(S) < sqrt(E S)")
    b1 = fm.forecast(fits[(1, "B1_HV22")], r, plan[0]["scoring_origins"][:3], fold=1, secondary=True)
    check("hv22_secondary_undefined", np.all(np.isnan(b1["rv5_secondary"])))

    # ---------------------------------------------------------------- 6. convergence to the unconditional variance
    conv = {}
    for m in ("B3_ARCH1_N", "B4_GARCH11_N"):
        f = fits[(2, m)]
        w, a, b = fm.recursion_params(f)
        path = gc.gjr_multistep(fm.forecast(f, r, [2300])["var_path"][0, 0] * 1e4, w, a, 0.0, b, 5000)
        unc = gc.unconditional_variance(w, a + b)
        conv[m] = [path[-1], unc, abs(path[-1] - unc) / unc]
    check("long_horizon_convergence_arch_garch", all(v[2] < 1e-9 for v in conv.values()), detail=conv,
          note="EWMA has no unconditional variance; its forecast stays flat (checked above)")

    # ---------------------------------------------------------------- 7. shock response
    f = fits[(3, "B4_GARCH11_N")]
    w, a, b = fm.recursion_params(f)
    t = int(plan[3]["scoring_origins"][50])
    bumped = r.copy()
    bumped[t] += 0.03                                  # a 3% shock on the origin day
    shock = {}
    for m in fm.F2_MODELS[1:]:
        fit = fits[(4, m)]
        w, a, b = fm.recursion_params(fit)
        base = fm.forecast(fit, r, [t])["var_path"][0] * 1e4
        hit = fm.forecast(fit, bumped, [t])["var_path"][0] * 1e4
        d = hit - base
        de2 = (fm.UNIT * bumped[t]) ** 2 - (fm.UNIT * r[t]) ** 2
        shock[m] = {"impact_h1": d[0], "expected_impact_h1": a * de2,
                    "decay_ratios": (d[1:] / d[:-1]).tolist(), "expected_ratio": a + b,
                    "half_life": gc.half_life(a + b)}
    ok = all(np.isclose(v["impact_h1"], v["expected_impact_h1"], rtol=1e-10)
             and np.allclose(v["decay_ratios"], v["expected_ratio"], rtol=1e-8) for v in shock.values())
    check("shock_response_impact_and_decay", ok, detail=shock)

    # ---------------------------------------------------------------- 8. no look-ahead
    la = {}
    for p in plan:
        end = p["outer_estimation"][1]
        tampered = r.copy()
        tampered[end + 1:] = np.random.default_rng(SEED + 13).standard_normal(N_SESSIONS - end - 1) * 0.05
        for m in fm.F2_MODELS:
            f0, f1 = fm.fit_model(m, r, p["outer_estimation"]), fm.fit_model(m, tampered, p["outer_estimation"])
            same_params = f0.params == f1.params and f0.sigma2_0 == f1.sigma2_0 or m == "B1_HV22"
            la[(p["fold"], m, "params")] = bool(same_params)
    check("parameters_unchanged_when_post_estimation_returns_altered", all(la.values()))

    org = plan[1]["scoring_origins"]
    ok, changed = True, True
    for m in fm.F2_MODELS:
        f = fits[(2, m)]
        for t in org[[0, 50, 200, 251]]:
            tampered = r.copy()
            tampered[t + 1:] = np.random.default_rng(int(t)).standard_normal(N_SESSIONS - t - 1) * 0.05
            a1 = fm.forecast(f, r, [t])["rv5"]
            a2 = fm.forecast(f, tampered, [t])["rv5"]
            a3 = fm.forecast(f, r[: t + 1], [t])["rv5"]          # truncated: nothing after t exists
            ok &= bool(np.array_equal(a1, a2) and np.array_equal(a1, a3))
            moved = r.copy()
            moved[t] *= 3
            changed &= bool(not np.array_equal(a1, fm.forecast(f, moved, [t])["rv5"]))
    check("forecasts_unchanged_when_future_returns_altered", ok and changed,
          note="tampered future, truncated series and a changed r_t (which must move the forecast)")

    # Batch vs one-at-a-time: forecasting all 252 origins at once equals forecasting each separately.
    f = fits[(2, "B4_GARCH11_N")]
    batch = fm.forecast(f, r, org)["rv5"]
    single = np.array([fm.forecast(f, r[: t + 1], [t])["rv5"][0] for t in org])
    check("batch_equals_sequential_origin_by_origin", np.array_equal(batch, single))

    # Purge-gap sessions are state updates, not skipped: altering r[2431] moves fold-2 forecasts after it.
    gap_t = 2431
    alt = r.copy()
    alt[gap_t] += 0.02
    before = org[org < gap_t]
    after = org[org > gap_t]
    fa, fb_ = fm.forecast(f, r, org)["rv5"], fm.forecast(f, alt, org)["rv5"]
    check("purge_gap_returns_update_state",
          np.array_equal(fa[: before.size], fb_[: before.size]) and np.all(fa[before.size:] != fb_[before.size:])
          and gap_t not in org, origins_before_gap=before.size, origins_after_gap=after.size)

    # Missing returns abort; forecasts inside the estimation window are refused.
    holes = r.copy()
    holes[1000] = np.nan
    try:
        fm.fit_model("B4_GARCH11_N", holes, plan[0]["outer_estimation"])
        abort_fit = False
    except ValueError:
        abort_fit = True
    holes = r.copy()
    holes[2100] = np.nan
    try:
        fm.forecast(fits[(1, "B4_GARCH11_N")], holes, [2200])
        abort_fc = False
    except ValueError:
        abort_fc = True
    try:
        fm.forecast(fits[(1, "B4_GARCH11_N")], r, [1976])
        inside = False
    except ValueError:
        inside = True
    check("missing_return_aborts_and_in_window_origins_refused", abort_fit and abort_fc and inside)

    # ---------------------------------------------------------------- 9. units
    f = fits[(1, "B4_GARCH11_N")]
    w, a, b = fm.recursion_params(f)
    t = plan[0]["scoring_origins"]
    dec = r[f.est_window[0]:t[-1] + 1]
    s_dec = gc.garch_variance(dec, w / 1e4, a, b, f.sigma2_0 / 1e4)
    nxt = (w / 1e4 + a * dec ** 2 + b * s_dec)[t - f.est_window[0]]
    fc = fm.forecast(f, r, t)
    x = fm.UNIT * r[f.est_window[0]:f.est_window[1] + 1]
    xd = x / fm.UNIT
    ll_pct = -gc.gaussian_nll(x, gc.garch_variance(x, w, a, b, f.sigma2_0))
    ll_dec = -gc.gaussian_nll(xd, gc.garch_variance(xd, w / 1e4, a, b, f.sigma2_0 / 1e4))
    lam_scaled = fm.fit_model("B2b_EWMA_ML", 7.3 * r, (483, 1976)).params["lambda"]
    check("percent_decimal_unit_conversion",
          np.allclose(fc["var_path"][:, 0], nxt, rtol=1e-12)
          and abs(ll_dec - (ll_pct + x.size * np.log(fm.UNIT))) < 1e-6
          and abs(lam_scaled - fits[(1, "B2b_EWMA_ML")].params["lambda"]) < 1e-6
          and 0.005 < np.median(fc["rv5"]) < 0.05,
          median_rv5_decimal=float(np.median(fc["rv5"])), loglik_shift=ll_dec - ll_pct, expected_shift=x.size * np.log(100),
          note="variance / 1e4 = decimal; log-likelihood shifts by n ln 100; lambda scale-free")

    # ---------------------------------------------------------------- 10. HV22
    b1 = fm.forecast(fits[(1, "B1_HV22")], r, t)["rv5"]
    rv22 = np.sqrt(pd.Series(r ** 2).rolling(22).sum()).to_numpy()   # as python/01_prepare_ml_data.py
    check("hv22_matches_rolling_definition", np.allclose(b1, np.sqrt(5 / 22) * rv22[t], rtol=1e-12))

    # ---------------------------------------------------------------- 11. retry and failure rule
    class Fake:
        def __init__(self, flag, real):
            self.convergence_flag, self._r = flag, real
            self.params, self.std_err, self.loglikelihood = real.params, real.std_err, real.loglikelihood

    def make_fitter(fail_first):
        calls = []

        def fitter(model, sv):
            calls.append(None if sv is None else sv.tolist())
            real = model.fit(starting_values=sv, disp="off")
            return Fake(1 if len(calls) <= fail_first else 0, real)
        return fitter, calls

    fit_ok, calls_ok = make_fitter(1)
    g1 = fm.fit_model("B4_GARCH11_N", r, plan[0]["outer_estimation"], fitter=fit_ok)
    fit_bad, calls_bad = make_fitter(3)
    g3 = fm.fit_model("B4_GARCH11_N", r, plan[0]["outer_estimation"], fitter=fit_bad)
    try:
        fm.forecast(g3, r, plan[0]["scoring_origins"])
        refused = False
    except RuntimeError:
        refused = True
    var = float(np.mean(x * x))
    check("retry_then_failure_rule",
          g1.status == "ok" and len(calls_ok) == 2 and np.allclose(calls_ok[1], [var * 0.05, 0.05, 0.90])
          and g3.status == "failed" and len(calls_bad) == 3 and np.allclose(calls_bad[2], [var * 0.10, 0.10, 0.80])
          and refused and not g3.params,
          starts_tried_when_all_fail=calls_bad)

    # ---------------------------------------------------------------- export (synthetic)
    pd.DataFrame({"position": np.arange(N_SESSIONS), "r": r}).to_csv(TAB / "f2_synthetic_series.csv",
                                                                       index=False, float_format="%.17g")
    rows = []
    for p in plan:
        for m in fm.F2_MODELS:
            fc = fm.forecast(fits[(p["fold"], m)], r, p["scoring_origins"])
            for t_, v, path in zip(p["scoring_origins"], fc["rv5"], fc["var_path"]):
                rows.append({"fold": p["fold"], "model": m, "position": int(t_), "rv5": v, "var_h1": path[0]})
    pd.DataFrame(rows).to_csv(TAB / "f2_python_synthetic_forecasts.csv", index=False, float_format="%.17g")
    meta = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "arch": arch.__version__, "seed": SEED, "true_parameters_percent": TRUE, "n_sessions": N_SESSIONS,
            "data": "synthetic only", "failures": FAILURES,
            "fold_plan": [{"fold": p["fold"], "P0": p["P0"], "outer_estimation": p["outer_estimation"],
                           "inner_estimation": p["inner_estimation"],
                           "scoring_first_last": [int(p["scoring_origins"][0]), int(p["scoring_origins"][-1])],
                           "validation_first_last": [int(p["validation_origins"][0]),
                                                     int(p["validation_origins"][-1])]} for p in plan]}
    out = {"meta": meta, "checks": RESULTS,
           "fits": {f"fold{k}_{m}": fits[(k, m)].summary() for (k, m) in fits}}
    (TAB / "f2_python_synthetic.json").write_text(json.dumps(_plain(out), indent=1, allow_nan=False), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAILURES)}/{len(RESULTS)} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

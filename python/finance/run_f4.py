"""F4 execution on the development folds (design docs/finance/F4_design.md, revision 3, timing of section 3.2).

    .venv-finance\\Scripts\\python.exe python/finance/run_f4.py

1. Integrity as F2/F3: SHA-256 before parsing; audited folds; 1,008 origins equal the Ridge E0 reference.
2. Regressors aligned to variance dates (section 3.2): physics value for sigma2_t = stored row t (window ends r_{t-1});
   GX-RV value = ln RV22_past row t-1. The physics value for date 2990 is computed from snapshot returns.
3. Per fold: B4 reproduction checks 1-4 (section 8); the eight GX arms fitted on M with the frozen starts; forecasts
   (freeze primary, revert sensitivity), secondary mapping, overflow checks, approximation diagnostic.
4. The 72-test family (GX-H/PE/D vs B4 and vs GX-RV x 3 losses x 4 lags), Holm once; descriptive comparisons.
5. Secondary (descriptive): per-fold inner-validation selection over the 16 physics features.

Outputs: results/tables/finance/f4_results.json (aggregate); private/f4_forecasts.csv and
private/f4_mathematica_input.json (git-ignored).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import arch
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import f2_models as fm  # noqa: E402
import f4_models as f4  # noqa: E402
import garch_core as gc  # noqa: E402
from run_f2 import clean, losses, score, sha256, METRICS  # noqa: E402
from verify_f4_timing import feature_fn  # noqa: E402

PROTOCOL = HERE / "f_protocol_v1.0.json"
SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
PHYS = {"H": "hurst_abs_r_252", "PE": "pe_abs_r_252_m3", "D": "diff_centered_252"}
ARMS = {"GX-H": ["H"], "GX-PE": ["PE"], "GX-D": ["D"], "GX-RV": ["RV"], "GX-ALL": ["H", "PE", "D"],
        "GX-ALL-noH": ["PE", "D"], "GX-ALL-noPE": ["H", "D"], "GX-ALL-noD": ["H", "PE"]}
TREAT = ["GX-H", "GX-PE", "GX-D"]


def window_of(name):
    return int(name.split("_")[-2] if name.startswith("pe_") else name.split("_")[-1])


def aligned_physics(df, col, r):
    """Value for variance date t = stored row t (t <= 2989); date 2990 computed from r[2990-w .. 2989]."""
    w = window_of(col)
    base = np.abs(r) if "_abs_r_" in col else r
    f = feature_fn(col)
    n = len(df)
    out = np.r_[df[col].to_numpy(float), f(base[n - w:n])]
    # the same function reproduces the last stored row (window r[n-1-w .. n-2])
    assert abs(f(base[n - 1 - w:n - 1]) - out[n - 1]) < 1e-12
    return out


def main():
    t0 = time.time()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = {}
    digest = sha256(SNAPSHOT)
    checks["snapshot_sha256"] = digest == protocol["input"]["sha256"]
    if not checks["snapshot_sha256"]:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")

    from walk_forward_xgboost import load_matched_data, load_ridge_reference, verify_alignment, TARGET
    from validate_xgboost_physics import dm_test, block_means, holm
    from validate_physics_gains import HAC_LAGS, BLOCK_LENGTHS, BOOTSTRAP_REPS, SEED as BOOT_SEED

    raw = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    assert raw.shape == tuple(protocol["input"]["expected_shape"])
    assert raw.Date.max() == pd.Timestamp(protocol["input"]["development_cutoff"])
    r = raw["r"].to_numpy(dtype=float)
    N = len(raw)
    matched = load_matched_data()
    plan = fm.checked_fold_plan(matched)
    checks["audited_and_independent_folds_agree"] = True
    target_at = dict(zip(matched.session_position.astype(int), matched[TARGET].to_numpy(dtype=float)))
    pos_to_row = {int(p): i for i, p in enumerate(matched.session_position)}
    origins = pd.concat([matched.iloc[[pos_to_row[int(t)] for t in p["scoring_origins"]]].assign(fold=p["fold"])
                         for p in plan], ignore_index=True)
    origins = origins[["Date", "fold", "session_position", TARGET]].rename(columns={TARGET: "actual"})
    ridge = load_ridge_reference()
    verify_alignment(origins, ridge)
    checks["origins_folds_targets_equal_ridge_reference"] = True
    actual = origins.actual.to_numpy()
    positions = origins.session_position.to_numpy()
    fold_id = origins.fold.to_numpy()

    d1 = pd.concat([pd.read_csv(ROOT / "results" / "tables" / "deep_learning" / "private" / "d1" / f"fold{k}_forecasts.csv",
                                parse_dates=["Date"], float_precision="round_trip") for k in range(1, 5)],
                   ignore_index=True).sort_values("Date", ignore_index=True)
    verify_alignment(d1, ridge)
    f2 = pd.read_csv(PRIVATE / "f2_forecasts.csv", parse_dates=["Date"], float_precision="round_trip")
    verify_alignment(f2, ridge)
    ref = {"B4_GARCH11_N": f2["B4_GARCH11_N|M|primary"].to_numpy(), "Ridge E0 Conventional": ridge.prediction.to_numpy(),
           "MLP D1 ensemble": d1.ensemble.to_numpy()}
    b4_secondary = f2["B4_GARCH11_N|M|secondary"].to_numpy()
    f2res = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ aligned regressors (variance dates 0 .. N)
    A = {key: aligned_physics(raw, col, r) for key, col in PHYS.items()}
    rv22 = raw["RV22_past"].to_numpy(float)
    A["RV"] = np.r_[np.nan, np.log(rv22)]                         # date t <- row t-1
    all_phys = [c for c in raw.columns if c.startswith(("hurst_", "pe_", "diff_"))]
    A16 = {c: aligned_physics(raw, c, r) for c in all_phys}
    rng_chk = np.random.default_rng(4)
    timing_dev = 0.0
    for key, col in PHYS.items():
        w, f = window_of(col), feature_fn(col)
        base = np.abs(r) if "_abs_r_" in col else r
        for t in rng_chk.integers(600, N, 20):
            timing_dev = max(timing_dev, abs(f(base[t - w:t]) - A[key][t]))
    checks["physics_value_for_date_t_uses_r_up_to_t_minus_1_max_dev"] = float(timing_dev)
    checks["rv_value_for_date_t_is_rv22_row_t_minus_1"] = bool(np.allclose(
        np.exp(A["RV"][1000]), np.sqrt(np.sum(r[1000 - 22:1000] ** 2)), rtol=1e-12))

    # ------------------------------------------------------------------ per fold
    fits, fcs, repro, diag, minput = {}, {}, {}, {}, {"folds": []}
    for p in plan:
        k = p["fold"]
        P0, E = p["outer_estimation"]
        so = p["scoring_origins"]
        last = int(so.max())
        x = 100 * r[P0:E + 1]
        x_path = 100 * r[P0:last + 1]
        oi = so - P0
        b4a = f2res["fits"][f"M|fold{k}|B4_GARCH11_N"]
        pb = b4a["params_percent_scale"]
        b4_theta = np.array([pb["omega"], pb["alpha"], pb["beta"]])
        b4_ll = b4a["loglik"]
        sel = fold_id == k

        # B4 reproduction (design section 8, checks 1-4)
        am = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        b4own = f4.fit_gx("B4", x, np.zeros((x.size, 0)), starts=[am.volatility.starting_values(x)])
        g0 = f4.GXFit(name="B4", k=0, status="ok", omega=b4_theta[0], alpha=b4_theta[1], beta=b4_theta[2],
                      sigma2_0=f4.start_value(*b4_theta, gc.backcast(x)))
        o0 = f4.forecast(g0, x_path, np.zeros((x_path.size + 1, 0)), oi)
        sec0 = f4.secondary_mapping(g0, o0["sigma2_next"], o0["c"], k, f4.MODEL_INDEX["B4_GARCH11_N"])
        repro[k] = {"own_fit_status": b4own.status,
                    "check1_param_max_rel": float(np.max(np.abs(b4own.theta / b4_theta - 1))),
                    "check1_loglik_abs": float(abs(b4own.loglik - b4_ll)),
                    "check1_own_loglik_minus_archived": float(b4own.loglik - b4_ll),
                    "check2_loglik_at_archived_abs": float(abs(f4.loglik_at(x, np.zeros((x.size, 0)), b4_theta) - b4_ll)),
                    "check3_forecast_max_rel": float(np.max(np.abs(f4.rv5(o0["var_path"]) / ref["B4_GARCH11_N"][sel] - 1))),
                    "check4_secondary_identical": bool(np.array_equal(sec0, b4_secondary[sel])),
                    "sigma2_0_identical": bool(g0.sigma2_0 == b4a["sigma2_0"])}
        repro[k]["pass"] = bool(b4own.status == "ok" and repro[k]["check1_param_max_rel"] <= 1e-4
                                and repro[k]["check1_loglik_abs"] <= 1e-6 and repro[k]["check2_loglik_at_archived_abs"] <= 1e-8
                                and repro[k]["check3_forecast_max_rel"] <= 1e-12 and repro[k]["check4_secondary_identical"])

        # arms
        mfold = {"fold": k, "P0": int(P0), "E": int(E), "last_origin": last, "scoring_positions": so.tolist(),
                 "b4_archived": {"omega": pb["omega"], "alpha": pb["alpha"], "beta": pb["beta"], "loglik": b4_ll},
                 "physics_date_2990": {key: float(A[key][N]) for key in PHYS}, "python": {}}
        for arm, keys in ARMS.items():
            rawZ = np.column_stack([A[q][P0:last + 2] for q in keys])
            try:
                Zs, m_, s_ = f4.standardise(rawZ, np.arange(1, E - P0 + 1))
            except FloatingPointError as exc:
                fits[(k, arm)] = f4.GXFit(name=arm, k=len(keys), attempts=[{"reason": repr(exc)}])
                continue
            fit = f4.fit_gx(arm, x, Zs[:E - P0 + 1], s1=b4_theta, b4_loglik=b4_ll)
            fits[(k, arm)] = fit
            fit.checks["standardisation"] = {"mean": m_.tolist(), "sd": s_.tolist()}
            zs_score = Zs[oi + 1]
            fit.checks["scoring_max_abs_z"] = float(np.max(np.abs(zs_score)))
            fit.checks["scoring_extrapolation_flag"] = bool(np.max(np.abs(zs_score)) > 10)
            if fit.status != "ok":
                continue
            out = f4.forecast(fit, x_path, Zs, oi)
            outr = f4.forecast(fit, x_path, Zs, oi, policy="revert")
            fit.checks["filtering"] = out["checks"]
            prim = f4.rv5(out["var_path"])
            if not (all(out["checks"].values()) and np.all(np.isfinite(prim)) and np.all(prim > 0)):   # R1 / section 8
                fit.status = "failed"
                fit.attempts.append({"reason": "filtering/forecast numerical check failed (R1)"})
                continue
            sec = f4.secondary_mapping(fit, out["sigma2_next"], out["c"], k, f4.MODEL_INDEX[arm])
            fcs[(k, arm)] = {"primary": prim, "revert": f4.rv5(outr["var_path"]), "secondary": sec,
                             "qlike_floor_count": int(np.sum(prim < 1e-6))}
            # frozen-feature approximation diagnostic on training dates: delta'(z_{d+4} - z_d), d = P0+1 .. E-4
            Ztr = Zs[:E - P0 + 1]
            dz = (Ztr[5:] - Ztr[1:-4]) @ fit.delta
            diag[(k, arm)] = {"abs_delta_dz_quantiles_50_95_max": [float(np.quantile(np.abs(dz), q)) for q in (0.5, 0.95)]
                              + [float(np.max(np.abs(dz)))],
                              "abs_exp_factor_minus_1_quantiles_50_95_max":
                                  [float(np.quantile(np.abs(np.expm1(dz)), q)) for q in (0.5, 0.95)]
                                  + [float(np.max(np.abs(np.expm1(dz))))],
                              "abs_dz_quantiles_50_95_max_per_regressor":
                                  [[float(np.quantile(np.abs(Ztr[5:, j] - Ztr[1:-4, j]), q)) for q in (0.5, 0.95)]
                                   + [float(np.max(np.abs(Ztr[5:, j] - Ztr[1:-4, j])))] for j in range(fit.k)]}
            if arm in TREAT + ["GX-RV"]:
                mfold["python"][arm] = {"theta": fit.theta.tolist(), "loglik": fit.loglik,
                                        "mean": m_.tolist(), "sd": s_.tolist()}
        minput["folds"].append(mfold)
        print(f"fold {k}: B4 repro {'PASS' if repro[k]['pass'] else 'FAIL'}  "
              + "  ".join(f"{a} {fits[(k, a)].status} d={np.round(fits[(k, a)].delta, 3).tolist()}" for a in ARMS)
              + f"  ({time.time() - t0:.0f} s)")
    checks["b4_reproduction_all_folds"] = all(v["pass"] for v in repro.values())

    def series(arm, key="primary"):
        out = np.full(len(origins), np.nan)
        for p in plan:
            if (p["fold"], arm) in fcs:
                out[fold_id == p["fold"]] = fcs[(p["fold"], arm)][key]
        return out

    # ------------------------------------------------------------------ scores
    def score_block(s):
        ok = np.isfinite(s)
        complete = [k for k in range(1, 5) if np.all(ok[fold_id == k])]
        if not complete:
            return {"complete_folds": []}
        sel = np.isin(fold_id, complete)
        return {"complete_folds": complete, "pooled": score(actual[sel], s[sel]),
                "by_fold": {str(k): score(actual[fold_id == k], s[fold_id == k]) for k in complete}}
    scores = {name: score_block(v) for name, v in ref.items()}
    for arm in ARMS:
        for key in ("primary", "revert", "secondary"):
            scores[f"{arm}|{key}"] = score_block(series(arm, key))

    # ------------------------------------------------------------------ the 72-test family
    family = [(f"{a} vs B4", a, series(a), "B4_GARCH11_N", ref["B4_GARCH11_N"]) for a in TREAT] + \
             [(f"{a} vs GX-RV", a, series(a), "GX-RV", series("GX-RV")) for a in TREAT]
    tests, intervals, comp_info = [], [], {}

    def compare(cid, a, b, lags, store_tests, store_intervals):
        complete = [k for k in range(1, 5) if np.all(np.isfinite(a[fold_id == k])) and np.all(np.isfinite(b[fold_id == k]))]
        status = "complete" if len(complete) == 4 else (f"incomplete ({len(complete)}/4 folds)" if complete else "not estimable")
        sel = np.isin(fold_id, complete)
        out = []
        if not complete:
            for metric in METRICS:
                for lag in lags:
                    out.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
                                "mean_loss_difference": None, "status": "not estimable (R4)"})
            store_tests.extend(out)
            return status, complete
        La, Lb = losses(actual[sel], a[sel]), losses(actual[sel], b[sel])
        for i, metric in enumerate(METRICS):
            dd = La[:, i] - Lb[:, i]
            for lag in lags:
                try:
                    stat, pval = dm_test(dd, lag, positions[sel])
                    out.append({"comparison": cid, "metric": metric, "lag": lag, "dm": float(stat),
                                "p_unadjusted": float(pval), "mean_loss_difference": float(dd.mean()), "status": status})
                except ValueError:
                    out.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
                                "mean_loss_difference": float(dd.mean()), "status": "degenerate HAC variance (R4)"})
        store_tests.extend(out)
        if store_intervals is not None:
            for length in BLOCK_LENGTHS:
                means = block_means(np.column_stack([La, Lb]), fold_id[sel], length, positions[sel])
                means[:, [0, 3]] = np.sqrt(means[:, [0, 3]])
                delta = means[:, :3] - means[:, 3:]
                for i, metric in enumerate(METRICS):
                    lo, hi = np.quantile(delta[:, i], [0.025, 0.975])
                    point = (np.sqrt(La[:, 0].mean()) - np.sqrt(Lb[:, 0].mean())) if i == 0 else float(La[:, i].mean() - Lb[:, i].mean())
                    store_intervals.append({"comparison": cid, "metric": metric, "block": length,
                                            "difference": float(point), "lower": float(lo), "upper": float(hi)})
        return status, complete

    for cid, mname, a, rname, b in family:
        status, complete = compare(cid, a, b, HAC_LAGS, tests, intervals)
        comp_info[cid] = {"model": mname, "reference": rname, "status": status, "complete_folds": complete}
    assert len(tests) == 72
    adj = holm(np.array([t["p_unadjusted"] for t in tests]))
    for t, h in zip(tests, adj):
        t["p_holm"] = float(h)
        t["reject_5pct_holm"] = bool(h < 0.05)
    hypotheses = []
    for cid, mname, _, rname, _ in family:
        for metric in METRICS:
            ts = [t for t in tests if t["comparison"] == cid and t["metric"] == metric]
            md = ts[0]["mean_loss_difference"]
            hypotheses.append({"comparison": cid, "model": mname, "reference": rname, "metric": metric,
                               "status": comp_info[cid]["status"], "mean_loss_difference": md,
                               "favours": None if md is None else (mname if md < 0 else rname),
                               "p_unadjusted_by_lag": {str(t["lag"]): t["p_unadjusted"] for t in ts},
                               "p_holm_by_lag": {str(t["lag"]): t["p_holm"] for t in ts},
                               "lags_rejecting_holm_5pct": [t["lag"] for t in ts if t["reject_5pct_holm"]]})

    # ------------------------------------------------------------------ descriptive comparisons (not in the family)
    descriptive, desc_int = [], []
    pairs = [("GX-RV vs B4", series("GX-RV"), ref["B4_GARCH11_N"]), ("GX-ALL vs B4", series("GX-ALL"), ref["B4_GARCH11_N"]),
             ("GX-ALL vs GX-RV", series("GX-ALL"), series("GX-RV"))] + \
            [(f"{a} vs GX-ALL", series(a), series("GX-ALL")) for a in ("GX-ALL-noH", "GX-ALL-noPE", "GX-ALL-noD")] + \
            [(f"{a} vs {rn}", series(a), ref[rn]) for a in TREAT + ["GX-RV"] for rn in ("Ridge E0 Conventional", "MLP D1 ensemble")] + \
            [(f"{a} revert vs {a} freeze", series(a, "revert"), series(a)) for a in TREAT + ["GX-RV"]]
    for cid, a, b in pairs:
        compare(cid, a, b, [10], descriptive, desc_int if "vs B4" in cid or "GX-ALL" in cid else None)

    # likelihood-ratio statistics vs archived B4 (descriptive; chi2 reference is approximate near the delta bounds)
    lr = {}
    for (k, arm), fit in fits.items():
        if fit.status == "ok":
            b4_ll = f2res["fits"][f"M|fold{k}|B4_GARCH11_N"]["loglik"]
            stat = 2 * (fit.loglik - b4_ll)
            lr[f"fold{k}|{arm}"] = {"lr": float(stat), "df": fit.k, "p_chi2": float(stats.chi2.sf(max(stat, 0), fit.k))}

    # ------------------------------------------------------------------ secondary: training-only selection over 16 features
    selection = {}
    for p in plan:
        k = p["fold"]
        P0, Ei = p["inner_estimation"]
        val = p["validation_origins"]
        y_val = np.array([target_at[int(t)] for t in val])
        xi = 100 * r[P0:Ei + 1]
        xv = 100 * r[P0:int(val.max()) + 1]
        ami = arch_model(xi, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
        b4i = f4.fit_gx("B4", xi, np.zeros((xi.size, 0)), starts=[ami.volatility.starting_values(xi)])
        qv = {}
        for c in all_phys:
            Zs, _, _ = f4.standardise(A16[c][P0:int(val.max()) + 2], np.arange(1, Ei - P0 + 1))
            fit = f4.fit_gx(c, xi, Zs[:Ei - P0 + 1], s1=b4i.theta, b4_loglik=b4i.loglik)
            if fit.status != "ok":
                continue
            o = f4.forecast(fit, xv, Zs, val - P0)
            pr = f4.rv5(o["var_path"])
            if all(o["checks"].values()) and np.all(np.isfinite(pr)) and np.all(pr > 0):
                qv[c] = score(y_val, pr)["qlike"]
        best = min(qv, key=lambda c: (qv[c], all_phys.index(c))) if qv else None
        selection[k] = {"selected": best, "validation_qlike": qv, "n_ok": len(qv)}
        if best is not None:
            P0, E = p["outer_estimation"]
            so = p["scoring_origins"]
            b4a = f2res["fits"][f"M|fold{k}|B4_GARCH11_N"]
            pb = b4a["params_percent_scale"]
            Zs, _, _ = f4.standardise(A16[best][P0:int(so.max()) + 2], np.arange(1, E - P0 + 1))
            fit = f4.fit_gx(best, 100 * r[P0:E + 1], Zs[:E - P0 + 1], s1=np.array([pb["omega"], pb["alpha"], pb["beta"]]),
                            b4_loglik=b4a["loglik"])
            selection[k]["outer_status"] = fit.status
            if fit.status == "ok":
                o = f4.forecast(fit, 100 * r[P0:int(so.max()) + 1], Zs, so - P0)
                fcs[(k, "GX-selected")] = {"primary": f4.rv5(o["var_path"])}
                selection[k]["delta"] = fit.delta.tolist()
        print(f"fold {k}: selected {best}")
    scores["GX-selected|primary"] = score_block(series("GX-selected"))
    compare("GX-selected vs B4", series("GX-selected"), ref["B4_GARCH11_N"], [10], descriptive, None)

    # ------------------------------------------------------------------ private outputs
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "f4_forecasts.csv")], cwd=ROOT).returncode != 0:
        raise SystemExit("private folder is not git-ignored: refusing to write dated forecasts")
    priv = origins[["Date", "fold", "session_position", "actual"]].copy()
    for arm in list(ARMS) + ["GX-selected"]:
        for key in ("primary", "revert", "secondary"):
            if any((k, arm) in fcs and key in fcs[(k, arm)] for k in range(1, 5)):
                priv[f"{arm}|{key}"] = series(arm, key)
    priv.to_csv(PRIVATE / "f4_forecasts.csv", index=False, float_format="%.17g")
    (PRIVATE / "f4_mathematica_input.json").write_text(json.dumps(clean(minput)), encoding="utf-8")

    # ------------------------------------------------------------------ aggregate output
    flags = {"failed": [f"fold{k}|{a}" for (k, a), f in fits.items() if f.status != "ok"],
             "needed_retry": [f"fold{k}|{a}" for (k, a), f in fits.items() if len(f.attempts) > 1],
             "delta_at_bound": [f"fold{k}|{a}" for (k, a), f in fits.items() if any(f.delta_at_bound)],
             "persistence_at_bound": [f"fold{k}|{a}" for (k, a), f in fits.items() if f.persistence_at_bound],
             "scoring_extrapolation_abs_z_above_10": [f"fold{k}|{a}" for (k, a), f in fits.items()
                                                      if f.checks.get("scoring_extrapolation_flag")],
             "qlike_floor_forecasts": int(sum(v.get("qlike_floor_count", 0) for v in fcs.values()))}
    out = {
        "meta": {"design": "docs/finance/F4_design.md revision 3, timing section 3.2 (confirmed)",
                 "protocol_sha256": sha256(PROTOCOL), "snapshot_sha256": digest,
                 "python": platform.python_version(), "arch": arch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "n_origins": int(len(origins)), "features": PHYS,
                 "monte_carlo": {"paths": f4.SIM_PATHS, "seed": "20261211 + 100*fold + model_index", "model_index": f4.MODEL_INDEX},
                 "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOT_SEED, "blocks": list(BLOCK_LENGTHS)},
                 "hac_lags": list(HAC_LAGS), "holm": "applied once to all 72 family tests",
                 "units": "decimal RV5; estimation on 100 r", "runtime_seconds": round(time.time() - t0, 1)},
        "checks": checks, "flags": flags, "b4_reproduction": {str(k): v for k, v in repro.items()},
        "fits": {f"fold{k}|{a}": f.summary() for (k, a), f in fits.items()},
        "likelihood_ratio_vs_B4": lr, "frozen_feature_diagnostic_training": {f"fold{k}|{a}": v for (k, a), v in diag.items()},
        "scores": scores, "comparisons": comp_info, "family_tests": tests, "hypotheses": hypotheses,
        "bootstrap_intervals": intervals, "descriptive_lag10_not_in_family": descriptive,
        "descriptive_bootstrap_intervals": desc_int, "secondary_selection": {str(k): v for k, v in selection.items()}}
    (TAB / "f4_results.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")

    print("checks:", checks)
    print("flags:", flags)
    for h in hypotheses:
        print(f"{h['comparison']:<16} {h['metric']:<5} diff {h['mean_loss_difference']:+.4g}  p "
              + " ".join(f"{v:.3f}" for v in h["p_unadjusted_by_lag"].values()) + "  holm "
              + " ".join(f"{v:.3f}" for v in h["p_holm_by_lag"].values()))
    print(f"runtime {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

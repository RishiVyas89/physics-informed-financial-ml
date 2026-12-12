"""F3 execution on the development folds (protocol python/finance/f_protocol_v1.0.json).

    .venv-finance\\Scripts\\python.exe python/finance/run_f3.py

Steps
1. Same integrity path as F2: SHA-256 before parsing; audited folds (independent plan must agree); the 1,008
   scoring origins, folds and targets equal the Ridge E0 reference; the MLP D1 five-seed ensemble (private) is the
   mean of its seeds and is aligned to the same origins.
2. Selection (decision 4): in each fold, A1-A5 are fitted on the inner window (P0 .. inner P_T + 5) and forecast the
   252 inner-validation origins with frozen parameters; the lowest validation QLIKE (primary mapping) wins, exact
   ties -> fewer parameters -> lower ID; R1-R3 for failures.
3. Scoring: A1-A5 are refitted on the outer window M (primary) and L (descriptive) and forecast the scoring origins.
   "F3 selected" is the fold's selected candidate's M forecasts (R3: no fallback).
4. The primary family: C1-C5 x {RMSE, MAE, QLIKE} x HAC lags {4, 10, 20, 40} = 60 tests; Holm applied once to all
   60 (decision 1). C1/C2 reuse the F2 forecasts and must reproduce the F2 p-values exactly. R4 for incomplete folds.

Outputs
    results/tables/finance/f3_results.json              aggregate only (no dates, no per-origin values)
    results/tables/finance/private/f3_forecasts.csv     dated per-origin forecasts (git-ignored)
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import egarch_sim as es  # noqa: E402
import f2_models as fm  # noqa: E402
import f3_models as f3  # noqa: E402
from run_f2 import clean, losses, score, sha256, METRICS  # noqa: E402

PROTOCOL = HERE / "f_protocol_v1.0.json"
SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
SEL = "F3_selected"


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

    # Reference forecasts: Ridge E0, MLP D1 ensemble (private), F2 B4 and EWMA94 (private F2 output).
    d1 = pd.concat([pd.read_csv(ROOT / "results" / "tables" / "deep_learning" / "private" / "d1" / f"fold{k}_forecasts.csv",
                                parse_dates=["Date"], float_precision="round_trip") for k in range(1, 5)],
                   ignore_index=True).sort_values("Date", ignore_index=True)
    seeds = ["42", "123", "2026", "31415", "27182"]
    checks["mlp_ensemble_is_mean_of_five_seeds"] = bool(np.max(np.abs(d1[seeds].mean(axis=1) - d1.ensemble)) < 1e-15)
    verify_alignment(d1, ridge)
    checks["mlp_origins_folds_targets_equal_ridge_reference"] = bool(np.array_equal(d1.session_position, positions))
    f2 = pd.read_csv(PRIVATE / "f2_forecasts.csv", parse_dates=["Date"], float_precision="round_trip")
    verify_alignment(f2, ridge)
    checks["f2_forecasts_aligned"] = True
    ref = {"Ridge E0 Conventional": ridge.prediction.to_numpy(), "MLP D1 ensemble": d1.ensemble.to_numpy(),
           "B4_GARCH11_N": f2["B4_GARCH11_N|M|primary"].to_numpy(), "B2_EWMA94": f2["B2_EWMA94|M|primary"].to_numpy()}

    # ------------------------------------------------------------------ inner validation and selection
    inner, selection = {}, {}
    for p in plan:
        k = p["fold"]
        val = p["validation_origins"]
        y_val = np.array([target_at[int(t)] for t in val])
        status, qv = {}, {}
        for m in f3.A_MODELS:
            fit = f3.fit_model(m, r, p["inner_estimation"])
            rec = {"fit": fit.summary(), "status": fit.status}
            if fit.status == "ok":
                fc = f3.forecast(fit, r, val, fold=k, secondary=False)     # CL-8: fresh stream, same seed
                if np.all(np.isfinite(fc["rv5"])) and np.all(fc["rv5"] > 0):
                    rec["validation"] = score(y_val, fc["rv5"])
                    qv[m] = rec["validation"]["qlike"]
                else:                                                      # R1 in the inner window
                    rec["status"] = "failed"
                    rec["fit"]["attempts"].append({"R1": "non-finite or non-positive validation forecast"})
            status[m] = rec["status"]
            inner[(k, m)] = rec
        sel = f3.select(qv, status)
        ranking = sorted(qv, key=lambda m: (qv[m], f3.n_params(m), f3.A_MODELS.index(m)))
        selection[k] = {"selected": sel, "ranking": ranking, "validation_qlike": qv, "inner_status": status,
                        "exact_tie_at_top": bool(len(ranking) > 1 and qv[ranking[0]] == qv[ranking[1]])}
        print(f"fold {k}: selected {sel}  " + "  ".join(f"{m.split('_')[0]} {qv.get(m, float('nan')):.4f}" for m in f3.A_MODELS))

    # ------------------------------------------------------------------ outer fits and forecasts
    fits, fc = {}, {}
    windows = {"M": lambda p: p["outer_estimation"], "L": lambda p: (1, p["outer_estimation"][1])}
    egarch_checks = []
    for wname, wfun in windows.items():
        for p in plan:
            k = p["fold"]
            for m in f3.A_MODELS:
                fit = f3.fit_model(m, r, wfun(p))
                fits[(wname, k, m)] = fit
                if fit.status != "ok":
                    continue
                out = f3.forecast(fit, r, p["scoring_origins"], fold=k, secondary=True)
                if not (np.all(np.isfinite(out["rv5"])) and np.all(out["rv5"] > 0)):     # R1
                    fit.status = "failed"
                    fit.attempts.append({"R1": "non-finite or non-positive primary forecast"})
                    continue
                fc[(wname, k, m)] = out
                if f3.is_egarch(m) and wname == "M":
                    so = p["scoring_origins"]
                    nxt = f3.filter_next(fit, r, int(so.max()))[so - fit.est_window[0]]
                    exact = f3.egarch_exact_path(fit, np.log(nxt)).sum(axis=1) / 1e4
                    zmc = (out["var_path"].sum(axis=1) - exact) / out["mc_se_sum_var"]
                    # arch cross-check: arch's simulation fed the same seeded draws, first three origins
                    rs = es.rng_for(k, f3.MODEL_INDEX[m])
                    vals = [fit.params["omega_arch"] if n == "omega" else fit.params[n] for n in f3._names(m)]
                    gaps = []
                    for i, t in enumerate(so[:3]):
                        res = f3._model(100 * r[fit.est_window[0]:t + 1], m).fix(vals)
                        sim = res.forecast(horizon=5, start=int(t - fit.est_window[0]), align="origin", reindex=False,
                                           method="simulation", simulations=f3.SIM_PATHS,
                                           rng=lambda size: es.draw(rs, f3.dist_of(m), size, fit.params.get("nu")))
                        gaps.append(float(np.max(np.abs(sim.variance.to_numpy()[0] / (out["var_path"][i] * 1e4) - 1))))
                    egarch_checks.append({"fold": k, "model": m,
                                          "sim_vs_exact_expected_variance_max_rel": float(np.max(np.abs(
                                              out["var_path"].sum(axis=1) / exact - 1))),
                                          "sim_vs_exact_max_abs_z": float(np.max(np.abs(zmc))),
                                          "sim_vs_exact_mean_z": float(np.mean(zmc)),
                                          "primary_rv5_exact_vs_sim_max_rel": float(np.max(np.abs(
                                              np.sqrt(exact) / out["rv5"] - 1))),
                                          "arch_seeded_rng_first3_max_rel": max(gaps)})
        print(f"window {wname} done ({time.time() - t0:.0f} s)")

    def series(wname, m, key="rv5"):
        out = np.full(len(origins), np.nan)
        for p in plan:
            if (wname, p["fold"], m) in fc:
                out[fold_id == p["fold"]] = fc[(wname, p["fold"], m)][key]
        return out

    def selected_series(key="rv5"):
        out = np.full(len(origins), np.nan)
        for p in plan:
            k, m = p["fold"], selection[p["fold"]]["selected"]
            if m is not None and ("M", k, m) in fc:                       # R3: no fallback
                out[fold_id == k] = fc[("M", k, m)][key]
        return out

    sel_primary, sel_secondary = selected_series(), selected_series("rv5_secondary")

    # ------------------------------------------------------------------ scores (descriptive)
    def score_block(s):
        ok = np.isfinite(s)
        complete = [k for k in range(1, 5) if np.all(ok[fold_id == k])]
        if not complete:
            return {"complete_folds": []}
        sel = np.isin(fold_id, complete)
        return {"complete_folds": complete, "pooled": score(actual[sel], s[sel]),
                "by_fold": {str(k): score(actual[fold_id == k], s[fold_id == k]) for k in complete}}
    scores = {name: score_block(v) for name, v in ref.items()}
    for wname in windows:
        for m in f3.A_MODELS:
            scores[f"{m}|{wname}|primary"] = score_block(series(wname, m))
            scores[f"{m}|{wname}|secondary"] = score_block(series(wname, m, "rv5_secondary"))
    scores[f"{SEL}|M|primary"] = score_block(sel_primary)
    scores[f"{SEL}|M|secondary"] = score_block(sel_secondary)

    # ------------------------------------------------------------------ the primary family
    family = [("C1", "B4_GARCH11_N", ref["B4_GARCH11_N"], "Ridge E0 Conventional", ref["Ridge E0 Conventional"]),
              ("C2", "B4_GARCH11_N", ref["B4_GARCH11_N"], "B2_EWMA94", ref["B2_EWMA94"]),
              ("C3", SEL, sel_primary, "B4_GARCH11_N", ref["B4_GARCH11_N"]),
              ("C4", SEL, sel_primary, "Ridge E0 Conventional", ref["Ridge E0 Conventional"]),
              ("C5", SEL, sel_primary, "MLP D1 ensemble", ref["MLP D1 ensemble"])]
    tests, intervals, comp_info = [], [], {}
    for cid, mname, a, rname, b in family:
        complete = [k for k in range(1, 5) if np.all(np.isfinite(a[fold_id == k])) and np.all(np.isfinite(b[fold_id == k]))]
        status = "complete" if len(complete) == 4 else (f"incomplete ({len(complete)}/4 folds)" if complete else "not estimable")
        comp_info[cid] = {"model": mname, "reference": rname, "complete_folds": complete, "status": status}
        sel = np.isin(fold_id, complete)
        if not complete:
            for metric in METRICS:
                for lag in HAC_LAGS:
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
                                  "mean_loss_difference": None, "status": "not estimable (R4)"})
            continue
        La, Lb = losses(actual[sel], a[sel]), losses(actual[sel], b[sel])
        for i, metric in enumerate(METRICS):
            d = La[:, i] - Lb[:, i]
            for lag in HAC_LAGS:
                try:
                    stat, pval = dm_test(d, lag, positions[sel])
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": float(stat),
                                  "p_unadjusted": float(pval), "mean_loss_difference": float(d.mean()), "status": status})
                except ValueError:
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
                                  "mean_loss_difference": float(d.mean()),
                                  "status": "not estimable: degenerate HAC variance (R4)"})
        for length in BLOCK_LENGTHS:
            means = block_means(np.column_stack([La, Lb]), fold_id[sel], length, positions[sel])
            means[:, [0, 3]] = np.sqrt(means[:, [0, 3]])
            delta = means[:, :3] - means[:, 3:]
            for i, metric in enumerate(METRICS):
                lo, hi = np.quantile(delta[:, i], [0.025, 0.975])
                point = (np.sqrt(La[:, 0].mean()) - np.sqrt(Lb[:, 0].mean())) if i == 0 else float(La[:, i].mean() - Lb[:, i].mean())
                intervals.append({"comparison": cid, "metric": metric, "block": length, "difference": float(point),
                                  "lower": float(lo), "upper": float(hi)})
    assert len(tests) == 60
    adj = holm(np.array([t["p_unadjusted"] for t in tests]))
    for t, h in zip(tests, adj):
        t["p_holm"] = float(h)
        t["reject_5pct_holm"] = bool(h < 0.05)

    # C1/C2 must reproduce F2 exactly.
    f2res = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))
    f2p = {(t["comparison"], t["metric"], t["lag"]): t["p_unadjusted"] for t in f2res["dm_tests_unadjusted"]}
    dev = max(abs(t["p_unadjusted"] - f2p[(t["comparison"], t["metric"], t["lag"])]) for t in tests if t["comparison"] in ("C1", "C2"))
    checks["c1_c2_p_values_reproduce_f2"] = bool(dev < 1e-14)

    hypotheses = []
    for cid, mname, _, rname, _ in family:
        for metric in METRICS:
            ts = [t for t in tests if t["comparison"] == cid and t["metric"] == metric]
            hypotheses.append({"comparison": cid, "model": mname, "reference": rname, "metric": metric,
                               "status": comp_info[cid]["status"],
                               "mean_loss_difference": ts[0]["mean_loss_difference"],
                               "favours": None if ts[0]["mean_loss_difference"] is None else
                               (mname if ts[0]["mean_loss_difference"] < 0 else rname),
                               "dm_by_lag": {str(t["lag"]): t["dm"] for t in ts},
                               "p_unadjusted_by_lag": {str(t["lag"]): t["p_unadjusted"] for t in ts},
                               "p_holm_by_lag": {str(t["lag"]): t["p_holm"] for t in ts},
                               "lags_rejecting_holm_5pct": [t["lag"] for t in ts if t["reject_5pct_holm"]]})

    # ------------------------------------------------------------------ descriptive: each A model vs B4 (not in family)
    descriptive_vs_b4 = []
    for m in f3.A_MODELS:
        a = series("M", m)
        ok = np.isfinite(a)
        if not ok.all():
            continue
        La, Lb = losses(actual, a), losses(actual, ref["B4_GARCH11_N"])
        for i, metric in enumerate(METRICS):
            stat, pval = dm_test(La[:, i] - Lb[:, i], 10, positions)
            descriptive_vs_b4.append({"model": m, "metric": metric, "mean_loss_difference": float((La[:, i] - Lb[:, i]).mean()),
                                      "dm_lag10": float(stat), "p_unadjusted_lag10": float(pval)})

    # ------------------------------------------------------------------ private outputs
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "f3_forecasts.csv")], cwd=ROOT).returncode != 0:
        raise SystemExit("private folder is not git-ignored: refusing to write dated forecasts")
    priv = origins[["Date", "fold", "session_position", "actual"]].copy()
    for wname in windows:
        for m in f3.A_MODELS:
            priv[f"{m}|{wname}|primary"] = series(wname, m)
            priv[f"{m}|{wname}|secondary"] = series(wname, m, "rv5_secondary")
    priv[f"{SEL}|M|primary"], priv[f"{SEL}|M|secondary"] = sel_primary, sel_secondary
    priv.to_csv(PRIVATE / "f3_forecasts.csv", index=False, float_format="%.17g")

    # ------------------------------------------------------------------ aggregate output
    flags = {"failed": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if f.status != "ok"]
                       + [f"inner|fold{k}|{m}" for (k, m), v in inner.items() if v["status"] != "ok"],
             "nu_at_bound": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if getattr(f, "nu_at_bound", False)]
                            + [f"inner|fold{k}|{m}" for (k, m), v in inner.items() if v["fit"].get("nu_at_bound")],
             "needed_retry": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if len(f.attempts) > 1]
                             + [f"inner|fold{k}|{m}" for (k, m), v in inner.items() if len(v["fit"]["attempts"]) > 1]}
    own = [f.diagnostics for f in fits.values() if f.status == "ok"] + \
          [v["fit"]["diagnostics"] for v in inner.values() if v["fit"]["status"] == "ok"]
    checks["own_recursion_equals_arch_all_fits_max_rel"] = float(max(d["arch_cond_var_max_rel_gap"] for d in own))
    checks["own_loglik_equals_arch_all_fits_max_abs"] = float(max(d["own_loglik_gap"] for d in own))
    checks["egarch_arch_seeded_rng_max_rel"] = float(max(e["arch_seeded_rng_first3_max_rel"] for e in egarch_checks))
    out = {
        "meta": {"protocol": protocol["protocol_id"], "protocol_sha256": sha256(PROTOCOL), "snapshot_sha256": digest,
                 "python": platform.python_version(), "arch": arch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "n_origins": int(len(origins)),
                 "monte_carlo": {"paths": f3.SIM_PATHS, "seed": "20261211 + 100*fold + model_index (CL-1, CL-8)"},
                 "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOT_SEED, "blocks": list(BLOCK_LENGTHS)},
                 "hac_lags": list(HAC_LAGS), "holm": "applied once to all 60 tests (decision 1)",
                 "units": "decimal RV5; estimation on 100 r", "runtime_seconds": round(time.time() - t0, 1)},
        "checks": checks, "flags": flags, "selection": {str(k): v for k, v in selection.items()},
        "inner_validation": {f"fold{k}|{m}": {"status": v["status"], "validation": v.get("validation"),
                                              "fit": v["fit"]} for (k, m), v in inner.items()},
        "fits": {f"{w}|fold{k}|{m}": f.summary() for (w, k, m), f in fits.items()},
        "egarch_simulation_checks": egarch_checks,
        "scores": scores, "comparisons": comp_info, "family_tests": tests, "hypotheses": hypotheses,
        "bootstrap_intervals": intervals, "descriptive_vs_B4_not_in_family": descriptive_vs_b4}
    (TAB / "f3_results.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")

    print("checks:", checks)
    print("flags:", flags)
    for h in hypotheses:
        print(f"{h['comparison']} {h['metric']:<5} diff {h['mean_loss_difference']:+.4g}  p "
              + " ".join(f"{v:.3f}" for v in h["p_unadjusted_by_lag"].values()) + "  holm "
              + " ".join(f"{v:.3f}" for v in h["p_holm_by_lag"].values()))
    print(f"runtime {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

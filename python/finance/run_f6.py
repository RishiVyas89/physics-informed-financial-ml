"""F6: descriptive regime and stress analysis (docs/finance/F6_plan.md). No refitting, no confirmatory tests.

    .venv-finance\\Scripts\\python.exe python/finance/run_f6.py

Reads existing F2-F5 forecasts (private), archived parameter estimates, the Ridge E0 / MLP D1 references and the
checksummed snapshot. Writes results/tables/finance/f6_results.json (aggregate) and
results/tables/finance/private/f6_origin_regimes.csv (dated labels, git-ignored).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import garch_core as gc  # noqa: E402
from run_f2 import clean, sha256  # noqa: E402
from run_f4 import aligned_physics, PHYS  # noqa: E402

PROTOCOL = HERE / "f_protocol_v1.0.json"
SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
ROB = ROOT / "results" / "tables" / "robustness"
FLOOR = 1e-6
REGIMES = ["low", "medium", "high"]


def describe(y, p):
    if len(y) == 0:
        return {"n": 0}
    e = p - y
    ratio = (y / np.maximum(p, FLOOR)) ** 2
    se = e ** 2
    worst = np.argsort(se)[::-1][:max(1, int(np.ceil(0.05 * len(y))))]
    return {"n": int(len(y)), "rmse": float(np.sqrt(se.mean())), "mae": float(np.abs(e).mean()),
            "qlike": float(np.mean(ratio - np.log(ratio) - 1)), "mean_forecast_over_mean_target": float(p.mean() / y.mean()),
            "under_frequency": float(np.mean(e < 0)), "severe_under": int(np.sum(p < 0.5 * y)),
            "severe_under_share": float(np.mean(p < 0.5 * y)),
            "under_magnitude_p95": float(np.quantile(np.maximum(-e, 0), 0.95)),
            "worst5pct_share_of_squared_loss": float(se[worst].sum() / se.sum()) if se.sum() > 0 else None,
            "qlike_floor_count": int(np.sum(p < FLOOR))}


def main():
    t0 = time.time()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if sha256(SNAPSHOT) != protocol["input"]["sha256"]:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")
    from walk_forward_xgboost import load_matched_data, load_ridge_reference, verify_alignment, TARGET
    from evaluate_xgboost_physics import folds

    raw = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    r = raw["r"].to_numpy(float)
    matched = load_matched_data()
    checks = {}

    # ------------------------------------------------------------------ regimes (D6-C rules), then verification
    zone, extreme, thr, order = [], [], [], []
    for f, train, score, _, _ in folds(matched):
        train = train.iloc[19:]                                       # D4 eligibility rule
        lo, hi = train.RV22_past.quantile([1 / 3, 2 / 3])
        top = train[TARGET].quantile(.95)
        zone.extend(np.select([score.RV22_past <= lo, score.RV22_past <= hi], ["low", "medium"], default="high"))
        extreme.extend(score[TARGET].to_numpy() >= top)
        thr.append({"fold": int(f), "train_n": int(len(train)), "low_ceiling": float(lo), "medium_ceiling": float(hi),
                    "retrospective_cutoff": float(top)})
        order.append(score[["Date", "session_position"]].assign(fold=f))
    zone, extreme = np.array(zone), np.array(extreme)
    org = pd.concat(order, ignore_index=True)
    ridge = load_ridge_reference()
    tracked = pd.read_csv(ROB / "regime_thresholds.csv")
    dev = max(abs(tracked.loc[tracked.fold == t["fold"], c].item() - t[c])
              for t in thr for c in ("low_ceiling", "medium_ceiling", "retrospective_cutoff"))
    checks["thresholds_equal_tracked_d6c_max_abs"] = float(dev)
    checks["thresholds_equal_tracked_d6c"] = bool(dev <= 1e-15 and all(
        tracked.loc[tracked.fold == t["fold"], "train_n"].item() == t["train_n"] for t in thr))
    counts = {g: int(np.sum(zone == g)) for g in REGIMES}
    checks["regime_counts"] = counts
    checks["extreme_count"] = int(extreme.sum())
    checks["counts_129_224_655_140"] = counts == {"low": 129, "medium": 224, "high": 655} and int(extreme.sum()) == 140

    actual = matched.set_index("session_position").loc[org.session_position, TARGET].to_numpy()
    verify_alignment(org.assign(actual=actual), ridge)
    fold_id = org.fold.to_numpy()
    d1 = pd.concat([pd.read_csv(ROOT / "results" / "tables" / "deep_learning" / "private" / "d1" / f"fold{k}_forecasts.csv",
                                parse_dates=["Date"], float_precision="round_trip") for k in range(1, 5)],
                   ignore_index=True).sort_values("Date", ignore_index=True)
    assert np.array_equal(d1.session_position.to_numpy(), org.session_position.to_numpy())
    masks = {**{g: zone == g for g in REGIMES}, "retrospective_extreme": extreme, "retrospective_other": ~extreme}
    rob = pd.read_csv(ROB / "regimes.csv")
    worst_rel = 0.0
    for label, pred in [("Ridge/E0 Conventional", ridge.prediction.to_numpy()), ("D1/MLP", d1.ensemble.to_numpy())]:
        for g in REGIMES + ["retrospective_extreme"]:
            row = rob[(rob.model == label) & (rob.regime == g)].iloc[0]
            got = describe(actual[masks[g]], pred[masks[g]])
            if got["n"] != row.n or got["severe_under"] != row.severe_under:
                worst_rel = np.inf
            for c in ("rmse", "mae", "qlike"):
                worst_rel = max(worst_rel, abs(got[c] / row[c] - 1))
    checks["ridge_mlp_regime_stats_reproduce_tracked_max_rel"] = float(worst_rel)
    checks["membership_verified"] = bool(checks["thresholds_equal_tracked_d6c"] and checks["counts_129_224_655_140"]
                                         and worst_rel <= 1e-12)
    if not checks["membership_verified"]:
        print(checks)
        raise SystemExit("regime membership not verified: stop before any F6 statistic")

    # ------------------------------------------------------------------ forecasts (existing; no refitting)
    f2 = pd.read_csv(PRIVATE / "f2_forecasts.csv", float_precision="round_trip")
    f3 = pd.read_csv(PRIVATE / "f3_forecasts.csv", float_precision="round_trip")
    f4 = pd.read_csv(PRIVATE / "f4_forecasts.csv", float_precision="round_trip")
    for df in (f2, f3, f4):
        assert np.array_equal(df.session_position.to_numpy(), org.session_position.to_numpy())
        assert np.array_equal(df.actual.to_numpy(), actual)
    models = {m: f2[f"{m}|M|primary"].to_numpy() for m in ("B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N")}
    models.update({m: f3[f"{m}|M|primary"].to_numpy() for m in ("A1_GARCH11_t", "A2_GJR111_N", "A3_GJR111_t",
                                                                 "A4_EGARCH111_N", "A5_EGARCH111_GED", "F3_selected")})
    models.update({a: f4[f"{a}|primary"].to_numpy() for a in ("GX-H", "GX-PE", "GX-D", "GX-RV", "GX-ALL")})
    models["Ridge E0"] = ridge.prediction.to_numpy()
    models["MLP D1 ensemble"] = d1.ensemble.to_numpy()

    # A and B: performance and severe under-prediction by regime
    perf = {g: {m: describe(actual[mk], p[mk]) for m, p in models.items()} for g, mk in {"all": np.ones(len(actual), bool), **masks}.items()}
    for g, rows in perf.items():
        for metric in ("rmse", "mae", "qlike"):
            ranked = sorted(rows, key=lambda m: rows[m].get(metric, np.inf))
            for i, m in enumerate(ranked):
                rows[m][f"{metric}_rank"] = i + 1
                rows[m][f"{metric}_minus_B4"] = rows[m][metric] - rows["B4_GARCH11_N"][metric] if rows[m]["n"] else None
    severe_in_extreme = {m: {"severe_total": int(np.sum(p < 0.5 * actual)),
                             "severe_in_extreme": int(np.sum((p < 0.5 * actual) & extreme)),
                             "severe_by_regime": {g: int(np.sum((p < 0.5 * actual) & (zone == g))) for g in REGIMES}}
                         for m, p in models.items()}
    by_fold_regime_counts = {str(k): {g: int(np.sum((fold_id == k) & (zone == g))) for g in REGIMES}
                             | {"extreme": int(np.sum((fold_id == k) & extreme))} for k in range(1, 5)}

    # C: VaR exceedances by regime
    f5 = pd.read_csv(PRIVATE / "f5_forecasts.csv", float_precision="round_trip")
    pos5 = f5.session_position.to_numpy()
    idx5 = np.searchsorted(org.session_position.to_numpy(), pos5)
    assert np.array_equal(org.session_position.to_numpy()[idx5], pos5) and len(pos5) == 1007
    loss = f5.loss_next.to_numpy()
    var_tab = {}
    for lvl in ("0.95", "0.99"):
        a = float(lvl)
        for m in ("HS500", "EWMA94_N", "B4_GARCH11_N", "A1_GARCH11_t", "F3_selected"):
            v = f5[f"{m}|{lvl}|VaR"].to_numpy()
            es = f5[f"{m}|{lvl}|ES"].to_numpy()
            hit = loss > v
            row = {}
            for g, mk in {"all": np.ones(len(loss), bool), **{k: mm[idx5] for k, mm in masks.items()}}.items():
                n = int(mk.sum())
                h = hit & mk
                row[g] = {"n": n, "exceedances": int(h.sum()), "expected": n * (1 - a),
                          "rate": float(h.sum() / n) if n else None,
                          "mean_loss_beyond_var": float(np.mean(loss[h] - v[h])) if h.any() else None,
                          "mean_loss_minus_es_on_exceedance": float(np.mean(loss[h] - es[h])) if h.any() else None}
            var_tab[f"{m}|{lvl}"] = row

    # D: persistence and negative-shock response across folds
    f2r = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))["fits"]
    f3r = json.loads((TAB / "f3_results.json").read_text(encoding="utf-8"))
    f4r = json.loads((TAB / "f4_results.json").read_text(encoding="utf-8"))["fits"]
    dyn = []
    for k in range(1, 5):
        for m, src in [("B4_GARCH11_N", f2r), ("A1_GARCH11_t", f3r["fits"]), ("A2_GJR111_N", f3r["fits"]),
                       ("A3_GJR111_t", f3r["fits"]), ("A4_EGARCH111_N", f3r["fits"]), ("A5_EGARCH111_GED", f3r["fits"])]:
            s = src[f"M|fold{k}|{m}"]
            p = s["params_percent_scale"]
            row = {"fold": k, "model": m, "persistence": s["persistence"], "half_life": s["half_life"],
                   "unconditional_variance_percent2": s["unconditional_variance_percent2"],
                   "params": p, "robust_se": s["robust_se"],
                   "selected_in_F3": f3r["selection"][str(k)]["selected"] == m}
            if "GJR" in m:
                h = s["unconditional_variance_percent2"]
                row["news_impact_ratio_minus2_vs_plus2"] = (p["omega"] + (p["alpha"] + p["gamma"]) * 4 * h + p["beta"] * h) / \
                                                           (p["omega"] + p["alpha"] * 4 * h + p["beta"] * h)
            elif "EGARCH" in m:
                row["news_impact_ratio_minus2_vs_plus2"] = float(np.exp(-4 * p["gamma"]))
            else:
                row["news_impact_ratio_minus2_vs_plus2"] = 1.0
            dyn.append(row)
        for a in ("GX-H", "GX-PE", "GX-D", "GX-RV", "GX-ALL"):
            s = f4r[f"fold{k}|{a}"]
            per = s["alpha"] + s["beta"]
            dyn.append({"fold": k, "model": a, "persistence": per, "half_life": gc.half_life(per),
                        "delta": s["delta"], "robust_se": s["robust_se"], "news_impact_ratio_minus2_vs_plus2": 1.0})

    # E: physics features in turbulent periods (origin-time value = window ending at r_t, i.e. aligned date t+1)
    all_phys = [c for c in raw.columns if c.startswith(("hurst_", "pe_", "diff_"))]
    pos = org.session_position.to_numpy()
    rv22 = raw.RV22_past.to_numpy()[pos]
    feat_tab = {}
    for c in all_phys:
        A = aligned_physics(raw, c, r)
        val = A[pos + 1]
        z = np.empty_like(val)
        for p_ in folds_plan(matched):
            k, P0, E = p_
            tr = A[P0 + 1:E + 1]
            sel = fold_id == k
            z[sel] = (val[sel] - tr.mean()) / tr.std()
        row = {"spearman_with_rv22_at_origin": float(stats.spearmanr(val, rv22)[0]),
               "spearman_with_realised_target": float(stats.spearmanr(val, actual)[0])}
        for g, mk in masks.items():
            row[g] = {"mean_z": float(z[mk].mean()), "quartiles_z": [float(q) for q in np.quantile(z[mk], [0.25, 0.5, 0.75])]} \
                if mk.any() else {"n": 0}
        row["key_feature"] = c in PHYS.values()
        feat_tab[c] = row
    # F4 intercept multipliers exp(delta z) at the origin's next-session regressor
    mult = {}
    for a, keys in {"GX-H": ["H"], "GX-PE": ["PE"], "GX-D": ["D"], "GX-RV": ["RV"]}.items():
        out = np.empty(len(pos))
        for k in range(1, 5):
            s = f4r[f"fold{k}|{a}"]
            st = s["checks"]["standardisation"]
            sel = fold_id == k
            if a == "GX-RV":
                x = np.log(raw.RV22_past.to_numpy()[pos[sel]])       # date t+1 <- RV22 row t
            else:
                x = aligned_physics(raw, PHYS[keys[0]], r)[pos[sel] + 1]
            out[sel] = np.exp(s["delta"][0] * (x - st["mean"][0]) / st["sd"][0])
        mult[a] = {g: {"mean": float(out[mk].mean()), "quartiles": [float(q) for q in np.quantile(out[mk], [0.25, 0.5, 0.75])]}
                   for g, mk in masks.items() if mk.any()}

    # ------------------------------------------------------------------ outputs
    if subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "f6_origin_regimes.csv")], cwd=ROOT).returncode != 0:
        raise SystemExit("private folder is not git-ignored")
    org.assign(regime=zone, retrospective_extreme=extreme).to_csv(PRIVATE / "f6_origin_regimes.csv", index=False)
    out = {"meta": {"plan": "docs/finance/F6_plan.md", "descriptive_only": True, "no_refitting": True,
                    "severe_under_definition": "forecast < 0.5 x realised RV5", "qlike_floor": FLOOR,
                    "runtime_seconds": round(time.time() - t0, 1)},
           "checks": checks, "thresholds": thr, "counts_by_fold": by_fold_regime_counts,
           "performance_by_regime": perf, "severe_under_prediction": severe_in_extreme,
           "var_exceedances_by_regime": var_tab, "dynamics_by_fold": dyn,
           "physics_features_by_regime": feat_tab, "gx_intercept_multiplier_by_regime": mult}
    (TAB / "f6_results.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("checks:", checks)
    print(f"runtime {time.time() - t0:.1f} s")


def folds_plan(matched):
    import f2_models as fm
    return [(p["fold"], *p["outer_estimation"]) for p in fm.checked_fold_plan(matched)]


if __name__ == "__main__":
    main()

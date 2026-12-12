"""F2 execution on the development folds (protocol python/finance/f_protocol_v1.0.json).

    .venv-finance\\Scripts\\python.exe python/finance/run_f2.py

Steps
1. SHA-256 of the approved snapshot is verified before anything parses it.
2. Matched sample and folds come from the audited ML code (load_matched_data, evaluate_xgboost_physics.folds);
   the independent fold_plan must agree exactly (CL-5). The 1,008 scoring origins, folds and targets must equal
   the tracked Ridge E0 reference (atol 1e-12).
3. For each outer fold, every F2 model is fitted on the training-only window M (primary) and L (secondary),
   then filtered with frozen parameters through every session up to each scoring origin.
4. Primary and secondary mappings, losses (RMSE, MAE, variance QLIKE with the 1e-6 floor for QLIKE only),
   pooled and by fold; protocol comparisons C1 (B4 vs Ridge E0) and C2 (B4 vs EWMA94) with the reused
   session-aware HAC DM test (lags 4, 10, 20, 40) and paired within-fold block bootstrap (5, 20, 60).
   p-values are unadjusted: Holm is applied once to the full 60-test family after F3 (decision 1).
5. Rules R1-R5 (failures, incomplete folds, bounds) are applied exactly as frozen.

Outputs
    results/tables/finance/f2_results.json                aggregate only (no dates, no per-origin values)
    results/tables/finance/private/f2_forecasts.csv       dated per-origin forecasts (git-ignored)
    results/tables/finance/private/f2_real_windows.json   window positions for the Mathematica refit (git-ignored)
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import arch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import f2_models as fm  # noqa: E402

PROTOCOL = HERE / "f_protocol_v1.0.json"
SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
METRICS = ("rmse", "mae", "qlike")
FLOOR = 1e-6


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def losses(actual, pred):
    err = pred - actual
    q = (actual / np.maximum(pred, FLOOR)) ** 2
    return np.column_stack([err ** 2, np.abs(err), q - np.log(q) - 1])


def score(actual, pred):
    L = losses(actual, pred)
    return {"rmse": float(np.sqrt(L[:, 0].mean())), "mae": float(L[:, 1].mean()), "qlike": float(L[:, 2].mean()),
            "qlike_floor_count": int(np.sum(pred < FLOOR)), "n": int(len(actual)),
            "mean_forecast": float(pred.mean()), "mean_target": float(actual.mean())}


def clean(v):
    """Strict-JSON form: numpy scalars to Python, NaN/inf to null."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = {}
    digest = sha256(SNAPSHOT)
    checks["snapshot_sha256"] = digest == protocol["input"]["sha256"]
    if not checks["snapshot_sha256"]:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")

    from walk_forward_xgboost import load_matched_data, load_ridge_reference, verify_alignment, TARGET
    from validate_xgboost_physics import dm_test, block_means
    from validate_physics_gains import HAC_LAGS, BLOCK_LENGTHS, BOOTSTRAP_REPS, SEED as BOOT_SEED

    raw = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    assert raw.shape == tuple(protocol["input"]["expected_shape"])
    assert raw.Date.max() == pd.Timestamp(protocol["input"]["development_cutoff"])
    r = raw["r"].to_numpy(dtype=float)
    checks["returns_finite_from_position_1"] = bool(np.all(np.isfinite(r[1:])))
    matched = load_matched_data()
    plan = fm.checked_fold_plan(matched)                       # audited folds; independent plan must agree
    checks["audited_and_independent_folds_agree"] = True

    # Scoring origins and targets, aligned to the tracked Ridge E0 reference.
    pos_to_row = {int(p): i for i, p in enumerate(matched.session_position)}
    origins = pd.concat([matched.iloc[[pos_to_row[int(t)] for t in p["scoring_origins"]]].assign(fold=p["fold"])
                         for p in plan], ignore_index=True)
    origins = origins[["Date", "fold", "session_position", TARGET]].rename(columns={TARGET: "actual"})
    ridge = load_ridge_reference()
    verify_alignment(origins, ridge)
    checks["origins_folds_targets_equal_ridge_reference"] = True
    assert len(origins) == 1008 and origins.Date.max() <= pd.Timestamp(protocol["input"]["development_cutoff"])
    actual = origins.actual.to_numpy()
    positions = origins.session_position.to_numpy()
    fold_id = origins.fold.to_numpy()

    # ------------------------------------------------------------------ fit and forecast
    windows = {"M": lambda p: p["outer_estimation"], "L": lambda p: (1, p["outer_estimation"][1])}
    fits, fc = {}, {}
    for wname, wfun in windows.items():
        for p in plan:
            k = p["fold"]
            for m in fm.F2_MODELS:
                f = fm.fit_model(m, r, wfun(p))
                fits[(wname, k, m)] = f
                if f.status == "failed":
                    continue
                out = fm.forecast(f, r, p["scoring_origins"], fold=k, secondary=True)
                prim = out["rv5"]
                if not (np.all(np.isfinite(prim)) and np.all(prim > 0)):       # R1: no partial fold
                    f.status = "failed"
                    f.attempts.append({"R1": "non-finite or non-positive primary forecast"})
                    continue
                fc[(wname, k, m)] = out
    def series(wname, m, key="rv5"):
        """Forecasts over all 1,008 origins, NaN in folds where the model failed (R1)."""
        out = np.full(len(origins), np.nan)
        for p in plan:
            if (wname, p["fold"], m) in fc:
                out[fold_id == p["fold"]] = fc[(wname, p["fold"], m)][key]
        return out

    # ------------------------------------------------------------------ scores
    scores = {"reference_ridge_E0": {"pooled": score(actual, ridge.prediction.to_numpy()),
                                     "by_fold": {str(k): score(actual[fold_id == k], ridge.prediction.to_numpy()[fold_id == k])
                                                 for k in range(1, 5)}}}
    for wname in windows:
        for m in fm.F2_MODELS:
            for mapping, key in (("primary", "rv5"), ("secondary", "rv5_secondary")):
                s = series(wname, m, key)
                ok = np.isfinite(s)
                complete = [k for k in range(1, 5) if np.all(ok[fold_id == k])]
                if not complete:
                    continue
                sel = np.isin(fold_id, complete)
                scores[f"{m}|{wname}|{mapping}"] = {
                    "complete_folds": complete,
                    "pooled": score(actual[sel], s[sel]),
                    "by_fold": {str(k): score(actual[fold_id == k], s[fold_id == k]) for k in complete}}

    # ------------------------------------------------------------------ protocol comparisons C1, C2 (M, primary)
    comparisons = {"C1": ("B4_GARCH11_N", "Ridge E0 Conventional"), "C2": ("B4_GARCH11_N", "B2_EWMA94")}
    tests, intervals, comp_info = [], [], {}
    ridge_pred = ridge.prediction.to_numpy()
    for cid, (model, ref) in comparisons.items():
        a = series("M", model)
        b = ridge_pred if ref.startswith("Ridge") else series("M", ref)
        complete = [k for k in range(1, 5) if np.all(np.isfinite(a[fold_id == k])) and np.all(np.isfinite(b[fold_id == k]))]
        comp_info[cid] = {"model": model, "reference": ref, "complete_folds": complete,
                          "status": "complete" if len(complete) == 4 else (f"incomplete ({len(complete)}/4 folds)" if complete else "not estimable")}
        sel = np.isin(fold_id, complete)
        if not complete:
            for metric in METRICS:
                for lag in HAC_LAGS:
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
                                  "status": "not estimable (R4)"})
            continue
        La, Lb = losses(actual[sel], a[sel]), losses(actual[sel], b[sel])
        for i, metric in enumerate(METRICS):
            d = La[:, i] - Lb[:, i]
            for lag in HAC_LAGS:
                try:
                    stat, pval = dm_test(d, lag, positions[sel])
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": float(stat),
                                  "p_unadjusted": float(pval), "mean_loss_difference": float(d.mean()),
                                  "status": comp_info[cid]["status"]})
                except ValueError:
                    tests.append({"comparison": cid, "metric": metric, "lag": lag, "dm": None, "p_unadjusted": 1.0,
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

    # ------------------------------------------------------------------ private outputs
    PRIVATE.mkdir(parents=True, exist_ok=True)
    ignored = subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "f2_forecasts.csv")], cwd=ROOT).returncode == 0
    if not ignored:
        raise SystemExit("private folder is not git-ignored: refusing to write dated forecasts")
    priv = origins[["Date", "fold", "session_position", "actual"]].copy()
    priv["ridge_E0"] = ridge_pred
    for wname in windows:
        for m in fm.F2_MODELS:
            priv[f"{m}|{wname}|primary"] = series(wname, m)
            priv[f"{m}|{wname}|secondary"] = series(wname, m, "rv5_secondary")
            priv[f"{m}|{wname}|var_h1"] = np.concatenate([fc[(wname, p["fold"], m)]["var_path"][:, 0]
                                                          if (wname, p["fold"], m) in fc else np.full(252, np.nan) for p in plan])
    priv.to_csv(PRIVATE / "f2_forecasts.csv", index=False, float_format="%.17g")
    (PRIVATE / "f2_real_windows.json").write_text(json.dumps(
        {"folds": [{"fold": p["fold"], "M": list(p["outer_estimation"]), "L": [1, p["outer_estimation"][1]],
                    "scoring_positions": p["scoring_origins"].tolist()} for p in plan],
         "python_B4_M": {str(k): fits[("M", k, "B4_GARCH11_N")].params for k in range(1, 5)}}, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ aggregate output
    flags = {"failed": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if f.status == "failed"],
             "lambda_at_bound": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if f.boundary],
             "needed_retry": [f"{w}|fold{k}|{m}" for (w, k, m), f in fits.items() if len(f.attempts) > 1]}
    out = {
        "meta": {"protocol": protocol["protocol_id"], "protocol_sha256": sha256(PROTOCOL), "snapshot_sha256": digest,
                 "python": platform.python_version(), "arch": arch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "n_origins": int(len(origins)), "positions_first_last": [int(positions[0]), int(positions[-1])],
                 "monte_carlo": {"paths": fm.SIM_PATHS, "seed": "20261211 + 100*fold + model_index (CL-1)",
                                 "note": "L-window fits reuse the same seeds"},
                 "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOT_SEED, "blocks": list(BLOCK_LENGTHS)},
                 "hac_lags": list(HAC_LAGS),
                 "holm": "not applied in F2: the 60-test family is completed in F3 (decision 1)",
                 "units": "decimal RV5; estimation on 100 r"},
        "checks": checks, "flags": flags,
        "fold_plan": [{"fold": p["fold"], "M": list(p["outer_estimation"]), "L": [1, p["outer_estimation"][1]],
                       "scoring_positions_first_last": [int(p["scoring_origins"][0]), int(p["scoring_origins"][-1])]} for p in plan],
        "fits": {f"{w}|fold{k}|{m}": f.summary() for (w, k, m), f in fits.items()},
        "scores": scores, "comparisons": comp_info, "dm_tests_unadjusted": tests, "bootstrap_intervals": intervals}
    (TAB / "f2_results.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")

    print("checks:", checks)
    print("flags:", flags)
    hdr = f"{'model':<34}{'RMSE':>10}{'MAE':>10}{'QLIKE':>10}"
    print(hdr)
    for key, v in scores.items():
        if key.endswith("|primary") or key.startswith("reference"):
            print(f"{key:<34}{v['pooled']['rmse']:>10.6f}{v['pooled']['mae']:>10.6f}{v['pooled']['qlike']:>10.6f}")
    for t in tests:
        if t["lag"] == 10:
            print(t)
    return 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

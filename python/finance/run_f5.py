"""F5 one-day VaR/ES on the development folds (protocol v1.0 `risk_F5_outline`; conventions CL-11 to CL-17).

    .venv-finance\\Scripts\\python.exe python/finance/run_f5.py

Models: historical simulation (500), EWMA94 Gaussian, B4 Gaussian, A1 Student-t, F3 selected (per fold, own law).
Origins: the 1,008 scoring origins whose r_{t+1} lies in the snapshot (1,007; the last origin is excluded).
Parametric models use the same training-only M-window fits as F2/F3; their parameters must equal the committed ones.

Outputs
    results/tables/finance/f5_results.json            aggregate only (no dates, no per-origin values)
    results/tables/finance/private/f5_forecasts.csv   dated per-origin VaR/ES and losses (git-ignored)
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import f2_models as fm  # noqa: E402
import f3_models as f3  # noqa: E402
import f5_risk as fr  # noqa: E402
from run_f2 import clean, sha256  # noqa: E402

PROTOCOL = HERE / "f_protocol_v1.0.json"
SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
MODELS = ("HS500", "EWMA94_N", "B4_GARCH11_N", "A1_GARCH11_t", "F3_selected")
SEED_MF, SEED_Z2, SEED_CMC = 20261216, 20261316, 20261416
REPS = 10_000


def seed(base, m, a):
    return np.random.RandomState(base + 10 * (MODELS.index(m) + 1) + (0 if a == 0.95 else 1))


def main():
    t0 = time.time()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = {}
    digest = sha256(SNAPSHOT)
    checks["snapshot_sha256"] = digest == protocol["input"]["sha256"]
    if not checks["snapshot_sha256"]:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")
    from walk_forward_xgboost import load_matched_data
    from validate_xgboost_physics import dm_test
    from validate_physics_gains import HAC_LAGS

    raw = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    assert raw.shape == tuple(protocol["input"]["expected_shape"])
    assert raw.Date.max() == pd.Timestamp(protocol["input"]["development_cutoff"])
    r = raw["r"].to_numpy(dtype=float)
    plan = fm.checked_fold_plan(load_matched_data())
    checks["audited_and_independent_folds_agree"] = True

    # Origins whose r_{t+1} is in the snapshot.
    all_origins = np.concatenate([p["scoring_origins"] for p in plan])
    fold_all = np.concatenate([np.full(len(p["scoring_origins"]), p["fold"]) for p in plan])
    keep = all_origins + 1 <= len(r) - 1
    excluded = [{"position": int(t), "date": "development cutoff (last session)"} for t in all_origins[~keep]]
    origins, fold_id = all_origins[keep], fold_all[keep]
    checks["origins_1007_last_excluded"] = bool(len(origins) == 1007 and list(all_origins[~keep]) == [len(r) - 1])
    loss = -r[origins + 1]
    assert np.all(np.isfinite(loss))

    # ------------------------------------------------------------------ one-step sigma per parametric model
    f2res = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))
    f3res = json.loads((TAB / "f3_results.json").read_text(encoding="utf-8"))
    selected = {int(k): v["selected"] for k, v in f3res["selection"].items()}
    f2priv = pd.read_csv(PRIVATE / "f2_forecasts.csv", float_precision="round_trip")
    sigma = {m: np.full(len(origins), np.nan) for m in MODELS[1:]}
    law = {m: [None] * len(origins) for m in MODELS[1:]}                # (dist, nu) per origin
    param_dev = 0.0
    for p in plan:
        k = p["fold"]
        sel = fold_id == k
        so = origins[sel]
        for m, src in (("EWMA94_N", "B2_EWMA94"), ("B4_GARCH11_N", "B4_GARCH11_N")):
            fit = fm.fit_model(src, r, p["outer_estimation"])
            ref = f2res["fits"][f"M|fold{k}|{src}"]["params_percent_scale"]
            param_dev = max([param_dev] + [abs(fit.params[n] - ref[n]) for n in ref])
            _, s_next = fm.filter_variance(fit, r, int(so.max()))
            sigma[m][sel] = np.sqrt(s_next[so - fit.est_window[0]]) / fm.UNIT
            for i in np.where(sel)[0]:
                law[m][i] = ("normal", None)
        for m, src in (("A1_GARCH11_t", "A1_GARCH11_t"), ("F3_selected", selected[k])):
            fit = f3.fit_model(src, r, p["outer_estimation"])
            ref = f3res["fits"][f"M|fold{k}|{src}"]["params_percent_scale"]
            param_dev = max([param_dev] + [abs(fit.params[n] - ref[n]) for n in ref])
            nxt = f3.filter_next(fit, r, int(so.max()))[so - fit.est_window[0]]
            sigma[m][sel] = np.sqrt(nxt) / fm.UNIT
            for i in np.where(sel)[0]:
                law[m][i] = (f3.dist_of(src), fit.params.get("nu"))
    checks["refitted_parameters_equal_committed_f2_f3_max_abs_dev"] = float(param_dev)
    checks["refitted_parameters_equal_committed"] = bool(param_dev == 0.0)
    # B4 one-step variance must equal F2's committed private h = 1 variance.
    f2_pos = f2priv.session_position.to_numpy()
    f2_h1 = dict(zip(f2_pos, f2priv["B4_GARCH11_N|M|var_h1"].to_numpy()))
    b4_dev = float(np.max(np.abs(sigma["B4_GARCH11_N"] ** 2 / np.array([f2_h1[t] for t in origins]) - 1)))
    checks["b4_one_step_variance_equals_f2_rel_dev"] = b4_dev

    # ------------------------------------------------------------------ VaR / ES per model and level
    results, priv = {}, pd.DataFrame({"Date": raw.Date.to_numpy()[origins], "fold": fold_id, "session_position": origins,
                                      "loss_next": loss})
    hs_window = np.stack([-r[t - fr.HS_WINDOW + 1:t + 1] for t in origins])            # for the Z2 sampler
    for a in fr.LEVELS:
        for m in MODELS:
            if m == "HS500":
                var, es = fr.hs_var_es(r, origins, a)
                sig = np.ones(len(origins))

                def sampler(rs, k, W=hs_window):
                    idx = rs.randint(0, W.shape[1], size=(k, W.shape[0]))
                    return np.take_along_axis(np.broadcast_to(W, (k,) + W.shape), idx[:, :, None], axis=2)[:, :, 0]
            else:
                sig = sigma[m]
                qe = {}
                var, es = np.empty(len(origins)), np.empty(len(origins))
                for i, (d, nu) in enumerate(law[m]):
                    key = (d, nu)
                    if key not in qe:
                        qe[key] = fr.quantile_es(d, a, nu)
                    var[i], es[i] = sig[i] * qe[key][0], sig[i] * qe[key][1]
                laws = law[m]

                def sampler(rs, k, sig=sig, laws=laws):
                    out = np.empty((k, len(sig)))
                    groups = {}
                    for i, key in enumerate(laws):
                        groups.setdefault(key, []).append(i)
                    for (d, nu), idx in groups.items():           # deterministic group order (insertion order)
                        out[:, idx] = sig[idx][None, :] * fr.draw(rs, d, (k, len(idx)), nu)
                    return out
            hits = loss > var
            kup = fr.kupiec(hits, a)
            chr_ = fr.christoffersen(hits, origins, fold_id, a)
            chr_.update(fr.christoffersen_mc(hits, origins, fold_id, a, seed(SEED_CMC, m, a), reps=REPS))
            mf = fr.mcneil_frey(loss, var, es, sig, seed(SEED_MF, m, a), reps=REPS)
            z2 = fr.z2_test(loss, var, es, a, sampler, seed(SEED_Z2, m, a), sims=REPS)
            pb, fz = fr.pinball(loss, var, a), fr.fz0(loss, var, es, a)
            by_fold = {str(k): {"n": int(np.sum(fold_id == k)), "exceedances": int(hits[fold_id == k].sum()),
                                "pinball": float(pb[fold_id == k].mean()), "fz0": float(fz[fold_id == k].mean())}
                       for k in range(1, 5)}
            results[f"{m}|{a}"] = {"model": m, "level": a, "kupiec": kup, "christoffersen": chr_,
                                   "mcneil_frey": mf, "acerbi_szekely_z2": z2,
                                   "pinball_mean": float(pb.mean()), "fz0_mean": float(fz.mean()),
                                   "mean_var": float(var.mean()), "mean_es": float(es.mean()), "by_fold": by_fold,
                                   "_pb": pb, "_fz": fz}
            priv[f"{m}|{a}|VaR"], priv[f"{m}|{a}|ES"] = var, es
        print(f"level {a} done ({time.time() - t0:.0f} s)")

    # Descriptive comparisons with B4 (pinball, FZ0), unadjusted.
    comparisons = []
    for a in fr.LEVELS:
        base = results[f"B4_GARCH11_N|{a}"]
        for m in MODELS:
            if m == "B4_GARCH11_N":
                continue
            cur = results[f"{m}|{a}"]
            for name, key in (("pinball", "_pb"), ("fz0", "_fz")):
                d = cur[key] - base[key]
                row = {"level": a, "model": m, "reference": "B4_GARCH11_N", "loss": name, "mean_difference": float(d.mean())}
                for lag in HAC_LAGS:
                    stat, pval = dm_test(d, lag, origins)
                    row[f"dm_lag{lag}"], row[f"p_unadjusted_lag{lag}"] = float(stat), float(pval)
                comparisons.append(row)
    for v in results.values():
        v.pop("_pb"), v.pop("_fz")

    PRIVATE.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "check-ignore", "-q", str(PRIVATE / "f5_forecasts.csv")], cwd=ROOT).returncode != 0:
        raise SystemExit("private folder is not git-ignored: refusing to write dated forecasts")
    priv.to_csv(PRIVATE / "f5_forecasts.csv", index=False, float_format="%.17g")

    out = {"meta": {"protocol": protocol["protocol_id"], "protocol_sha256": sha256(PROTOCOL), "snapshot_sha256": digest,
                    "python": platform.python_version(), "n_origins": int(len(origins)),
                    "n_by_fold": {str(k): int(np.sum(fold_id == k)) for k in range(1, 5)},
                    "excluded_origins": len(excluded), "excluded_reason": "r_{t+1} outside the snapshot (development cutoff)",
                    "f3_selected_by_fold": {str(k): v for k, v in selected.items()},
                    "reps": REPS, "seeds": "CL-17", "multiplicity": "F5 backtests are adequacy diagnostics, unadjusted (CL-17)",
                    "runtime_seconds": round(time.time() - t0, 1)},
           "checks": checks, "results": results, "descriptive_vs_B4": comparisons}
    (TAB / "f5_results.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")

    print("checks:", checks)
    for key, v in results.items():
        c = v["christoffersen"]
        print(f"{key:<22} exc {v['kupiec']['exceedances']:>3}/{v['kupiec']['expected']:.1f}  POF p {v['kupiec']['p_value']:.3f}  "
              f"ind p {c['p_ind'] if c['p_ind'] is None else round(c['p_ind'], 3)} (mc {c['p_ind_mc']})  "
              f"cc p {c['p_cc'] if c['p_cc'] is None else round(c['p_cc'], 3)}  MF p {v['mcneil_frey']['p_value']}  "
              f"Z2 {v['acerbi_szekely_z2']['z2']:.3f} p {v['acerbi_szekely_z2']['p_value']:.4f}  "
              f"pinball {v['pinball_mean']:.6f}  FZ0 {v['fz0_mean']:.4f}")
    print(f"runtime {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sys.exit(main())

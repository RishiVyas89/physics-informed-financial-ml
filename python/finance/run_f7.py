"""F7: joint descriptive synthesis of the finance stream and D0-D6 (docs/finance/F7_plan.md, amendments §0).

No training, refitting, forecasting or inference. Reads the finance ledgers (F2-F4) and the archived per-origin ML
forecasts, verifies them against the archived aggregates within documented tolerances, and writes aggregate tables:
    results/tables/finance/f7_leaderboard.csv     91 models, pooled, ranks, sensitivity columns, provenance
    results/tables/finance/f7_folds.csv           91 models x 4 folds
    results/tables/finance/f7_regimes.csv         91 models x {low, medium, high, retrospective_extreme, retrospective_other}
    results/tables/finance/f7_physics_evidence.csv matched physics augmentations (archived ML matrix + F4 arms vs B4)
    results/tables/finance/f7_results.json        checks, tolerances, coverage, D5 subsection, F5 summary, panel
No dates and no per-origin values are written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
from run_f2 import sha256  # noqa: E402
from verify_f7_membership import ARCHIVES, SNAPSHOT, SNAPSHOT_SHA, reconstruct  # noqa: E402

T = ROOT / "results" / "tables"
FIN, PRIV, CON, ROB, DLT = T / "finance", T / "finance" / "private", T / "consolidated", T / "robustness", T / "deep_learning"
FLOOR = 1e-6
TOL_SAME = 1e-12                      # same environment: |d| <= 1e-12
TOL_ABS, TOL_REL = 1e-12, 1e-9        # cross-environment: |d| <= 1e-12 + 1e-9 |ref|
EXTRA_SHA = {  # per-origin ML archives not in the D2-D5 supplement; digests recorded in committed d3_reproducibility.json
    T / "xgboost" / "physics" / "predictions.csv": "ff8da95c4cd1074726dc59dd9ba44296e3763106990f6475c2ec25b21a4f3378",
    T / "xgboost" / "physics" / "fixed_predictions.csv": "92a55ec591e9d506ab3e9008a74738b3fdab7481964e3138510258e91bd8ed31",
}
PANEL = ["Ridge/E0 Conventional", "Ridge/E3 Absolute Physics", "Ridge/E5 All Physics", "XGB/tuned/X1", "XGB/tuned/X3",
         "D1/MLP", "D2/tuned/M10", "D3/LSTM", "D4/tuned/L1", "D4/tuned/L5", "D4/controlled/L5", "D5/P2", "D5/P4", "D5/P5",
         "B2_EWMA94", "B4_GARCH11_N", "A1_GARCH11_t", "A4_EGARCH111_N", "F3_selected", "GX-H", "GX-RV", "GX-ALL"]
FIN_MODELS = {"F2": ["B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N"],
              "F3": ["A1_GARCH11_t", "A2_GJR111_N", "A3_GJR111_t", "A4_EGARCH111_N", "A5_EGARCH111_GED", "F3_selected"],
              "F4": ["GX-H", "GX-PE", "GX-D", "GX-RV", "GX-ALL", "GX-ALL-noH", "GX-ALL-noPE", "GX-ALL-noD", "GX-selected"]}
SUBSETS = ["low", "medium", "high", "retrospective_extreme", "retrospective_other"]


def score(y, p):
    q = np.maximum(p, FLOOR)
    z = y ** 2 / q ** 2
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "mae": float(np.mean(np.abs(p - y))),
            "qlike": float(np.mean(z - np.log(z) - 1)), "qlike_floor_count": int(np.sum(p < FLOOR)),
            "raw_negative_count": int(np.sum(p < 0)), "severe_under": int(np.sum(p < 0.5 * y)),
            "mean_ratio": float(np.mean(p) / np.mean(y))}


def close(a, b, rel=True):
    return abs(a - b) <= (TOL_ABS + TOL_REL * abs(b) if rel else TOL_SAME)


def load_ml(order, date_to_pos, target):
    """Per-origin ML forecasts, as Series indexed by session_position, for every aligned configuration."""
    for path, sha in EXTRA_SHA.items():
        if sha256(path) != sha:
            raise SystemExit(f"{path} checksum mismatch: not parsed")
    for _, (path, sha, _) in ARCHIVES.items():
        if sha256(path) != sha:
            raise SystemExit(f"{path} checksum mismatch: not parsed")
    out = {}

    def by_date(df, prefix, rename=lambda m: m):
        for m, g in df.groupby("model"):
            pos = g.Date.map(date_to_pos)
            assert pos.notna().all() and np.array_equal(g.actual.to_numpy(), target.loc[pos].to_numpy())
            s = pd.Series(g.prediction.to_numpy(), index=pos.astype(int).to_numpy())
            key = prefix + rename(m)
            if key in out:   # duplicated configuration across archives must agree exactly
                assert np.array_equal(out[key].loc[s.index].to_numpy(), s.to_numpy()), key
            out[key] = s
    for f in (T / "physics_combined" / "physics_walk_forward_predictions.csv",
              T / "diffusion_combined" / "diffusion_walk_forward_predictions.csv"):
        by_date(pd.read_csv(f, float_precision="round_trip"), "Ridge/")
    by_date(pd.read_csv(T / "xgboost" / "physics" / "predictions.csv", float_precision="round_trip"), "XGB/tuned/")
    by_date(pd.read_csv(T / "xgboost" / "physics" / "fixed_predictions.csv", float_precision="round_trip"), "XGB/fixed/")
    d1 = pd.concat([pd.read_csv(DLT / "private" / "d1" / f"fold{k}_forecasts.csv", float_precision="round_trip")
                    for k in range(1, 5)])
    out["D1/MLP"] = pd.Series(d1.ensemble.to_numpy(), index=d1.session_position.to_numpy())
    arch = {ph: pd.read_csv(p, float_precision="round_trip") for ph, (p, _, _) in ARCHIVES.items()}
    for (phase, m), g in arch["D2"].groupby(["phase", "model"]):
        s = pd.Series(g.ensemble.to_numpy(), index=g.session_position.to_numpy())
        if m == "M1":      # alias of the canonical D1 MLP: must agree, not counted again
            assert np.allclose(s.loc[out["D1/MLP"].index], out["D1/MLP"], rtol=0, atol=1e-15)
            continue
        out[f"D2/{phase}/{m}"] = s
    d3 = arch["D3"]
    for c in ("LSTM", "Flat"):
        out[f"D3/{c}"] = pd.Series(d3[c].to_numpy(), index=d3.session_position.to_numpy())
    for (phase, grp), g in arch["D4"].groupby(["phase", "group"]):
        out[f"D4/{phase}/{grp}"] = pd.Series(g.ensemble.to_numpy(), index=g.session_position.to_numpy())
    for grp, g in arch["D5"].groupby("group"):
        if grp == "P0":    # P0 is the archived D1 MLP
            assert np.allclose(g.ensemble.to_numpy(), out["D1/MLP"].loc[g.session_position].to_numpy(), rtol=0, atol=1e-15)
            continue
        out[f"D5/{grp}"] = pd.Series(g.ensemble.to_numpy(), index=g.session_position.to_numpy())
    for ph, a in arch.items():
        assert np.array_equal(a.actual.to_numpy(), target.loc[a.session_position].to_numpy()), ph
    return {k: v.loc[order].to_numpy(float) for k, v in out.items()}


def main():
    if sha256(SNAPSHOT) != SNAPSHOT_SHA:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")
    from walk_forward_xgboost import load_matched_data, TARGET
    from evaluate_xgboost_physics import folds
    matched = load_matched_data()
    d4lab, _ = reconstruct(matched, folds, TARGET, 19)       # D4/D6-C assignments (verified in verify_f7_membership)
    d5lab, _ = reconstruct(matched, folds, TARGET, 0)
    order = d4lab.index.to_numpy()
    target = matched.set_index("session_position")[TARGET]
    y = target.loc[order].to_numpy(float)
    fold = np.concatenate([[k] * 252 for k in range(1, 5)])
    date_to_pos = dict(zip(pd.to_datetime(matched.Date).dt.strftime("%Y-%m-%d"), matched.session_position))
    checks = {"tolerances": {"same_environment_abs": TOL_SAME, "cross_environment": f"|d| <= {TOL_ABS} + {TOL_REL}*|ref|"}}

    # ---------------------------------------------------------------- forecasts
    ml = load_ml(order, date_to_pos, target)
    master = pd.read_csv(CON / "master_scores.csv")
    master = master[master.score_population == "development-1008"]
    pooled_ml = master[master.fold == 0].set_index("model_id")
    assert set(ml) == set(pooled_ml.index) and len(ml) == 71, sorted(set(ml) ^ set(pooled_ml.index))
    fin, fin_sens = {}, {}
    led = {k: pd.read_csv(PRIV / f"{k.lower()}_forecasts.csv", float_precision="round_trip") for k in ("F2", "F3", "F4")}
    for k, df in led.items():
        assert np.array_equal(df.session_position.to_numpy(), order) and np.array_equal(df.actual.to_numpy(), y)
    fj = {k: json.loads((FIN / f"{k.lower()}_results.json").read_text(encoding="utf-8"))["scores"] for k in ("F2", "F3", "F4")}
    worst_fin = 0.0
    for ph, models in FIN_MODELS.items():
        for m in models:
            col = f"{m}|M|primary" if ph != "F4" else f"{m}|primary"
            fin[m] = led[ph][col].to_numpy(float)
            arch = fj[ph][col]["pooled"]
            s = score(y, fin[m])
            worst_fin = max(worst_fin, *(abs(s[c] - arch[c]) for c in ("rmse", "mae", "qlike")))
            sec = col.replace("primary", "secondary")
            fin_sens[m] = {"secondary": score(y, led[ph][sec].to_numpy(float)) if sec in led[ph] else None,
                           "L_window": score(y, led[ph][f"{m}|L|primary"].to_numpy(float)) if f"{m}|L|primary" in led[ph] else None}
    checks["finance_ledgers_reproduce_json_max_abs"] = worst_fin
    checks["finance_ledgers_reproduce_json"] = worst_fin <= TOL_SAME

    # ---------------------------------------------------------------- pooled + folds, with ML reproduction check
    rows, frows, worst_ml = [], [], 0.0
    for m, p in {**ml, **fin}.items():
        s = score(y, p)
        stream = "ML (D0-D6)" if m in ml else "finance"
        phase = m.split("/")[0] if m in ml else next(ph for ph, ms in FIN_MODELS.items() if m in ms)
        if m in ml:
            a = pooled_ml.loc[m]
            ok = all(close(s[c], a[c]) for c in ("rmse", "mae", "qlike")) and s["raw_negative_count"] == a.negative_count \
                and s["qlike_floor_count"] == a.qlike_floor_count
            worst_ml = max(worst_ml, *(abs(s[c] - a[c]) / max(abs(a[c]), 1e-300) for c in ("rmse", "mae", "qlike")))
            if not ok:
                raise SystemExit(f"{m}: per-origin scores do not reproduce master_scores.csv within tolerance")
            src = "archived aggregate (master_scores.csv); per-origin recomputation agrees within tolerance"
            official = {c: float(a[c]) for c in ("rmse", "mae", "qlike")}
        else:
            src = "finance ledger; equals f2-f4_results.json within 1e-12"
            official = {c: s[c] for c in ("rmse", "mae", "qlike")}
        row = {"stream": stream, "phase": phase, "model_id": m, "panel": m in PANEL, "n": s["n"], **official,
               "raw_negative_count": s["raw_negative_count"], "qlike_floor_count": s["qlike_floor_count"],
               "severe_under": s["severe_under"], "mean_ratio": s["mean_ratio"], "source": src,
               "mapping": "sqrt(sum_h E sigma2) primary" if m in fin else "direct volatility forecast"}
        if m in fin:
            for lab, v in fin_sens[m].items():
                for c in ("rmse", "mae", "qlike"):
                    row[f"{lab}_{c}"] = v[c] if v else np.nan
        rows.append(row)
        for k in range(1, 5):
            sk = score(y[fold == k], p[fold == k])
            frows.append({"stream": stream, "model_id": m, "fold": k, **{c: sk[c] for c in ("rmse", "mae", "qlike")},
                          "severe_under": sk["severe_under"]})
    checks["ml_per_origin_reproduces_master_max_rel"] = worst_ml
    lb = pd.DataFrame(rows)
    for c in ("rmse", "mae", "qlike"):
        lb[f"{c}_rank"] = lb[c].rank(method="min").astype(int)
    lb = lb.sort_values("qlike_rank")
    assert len(lb) == 91 and (lb.stream == "finance").sum() == 20 and lb.panel.sum() == 22

    # ---------------------------------------------------------------- regimes (D4/D6-C labels) + coverage check
    rob = pd.read_csv(ROB / "regimes.csv")
    cov = rob.groupby("regime").model.nunique().to_dict()
    checks["regime_table_coverage"] = {"models_per_regime": cov, "all_71_models_in_all_4": bool(
        all(v == 71 for v in cov.values()) and set(rob.model) == set(ml)),
        "n_by_regime": rob.groupby("regime").n.unique().apply(lambda v: [int(x) for x in v]).to_dict()}
    masks4 = {"low": d4lab.regime.to_numpy() == "low", "medium": d4lab.regime.to_numpy() == "medium",
              "high": d4lab.regime.to_numpy() == "high", "retrospective_extreme": d4lab.extreme.to_numpy(bool)}
    masks4["retrospective_other"] = ~masks4["retrospective_extreme"]
    masks5 = {g: d5lab.regime.to_numpy() == g for g in ("low", "medium", "high")}
    rrows, worst_reg, sens, sens_at = [], 0.0, 0.0, None
    for m, p in {**ml, **fin}.items():
        for g in SUBSETS:
            mk = masks4[g]
            s = score(y[mk], p[mk])
            prov = "per-origin computation (new)"
            if m in ml and g != "retrospective_other":
                a = rob[(rob.model == m) & (rob.regime == g)].iloc[0]
                same = int(a.n) == s["n"] and int(a.severe_under) == s["severe_under"] and \
                    int(a.qlike_floor_count) == s["qlike_floor_count"] and int(a.raw_negative_count) == s["raw_negative_count"] \
                    and all(close(s[c], a[c]) for c in ("rmse", "mae", "qlike"))
                if not same:
                    raise SystemExit(f"{m} {g}: regime statistics do not reproduce robustness/regimes.csv")
                worst_reg = max(worst_reg, *(abs(s[c] - a[c]) / abs(a[c]) for c in ("rmse", "mae", "qlike")))
                prov = "archived aggregate (robustness/regimes.csv), newly verified per origin"
            if g in masks5:
                s5 = score(y[masks5[g]], p[masks5[g]])
                ch = abs(s5["qlike"] - s["qlike"]) / s["qlike"]
                if ch > sens:
                    sens, sens_at = ch, {"model": m, "regime": g, "qlike_d4_rule": s["qlike"], "qlike_d5_rule": s5["qlike"]}
            sq = (p[mk] - y[mk]) ** 2
            k5 = int(np.ceil(0.05 * mk.sum()))
            rrows.append({"stream": "ML (D0-D6)" if m in ml else "finance", "model_id": m, "subset": g,
                          "observable_at_origin": g in ("low", "medium", "high"), **s,
                          "worst5pct_sq_share": float(np.sort(sq)[::-1][:k5].sum() / sq.sum()), "provenance": prov})
    checks["ml_regime_stats_reproduce_robustness_max_rel"] = worst_reg
    checks["d5_rule_sensitivity_max_rel_change_in_regime_qlike"] = sens
    checks["d5_rule_sensitivity_at"] = sens_at
    reg = pd.DataFrame(rrows)
    for g in SUBSETS:
        mk = reg.subset == g
        for c in ("rmse", "mae", "qlike"):
            reg.loc[mk, f"{c}_rank"] = reg.loc[mk, c].rank(method="min").astype(int)

    # error concentration: archived ML table vs per-origin (whole sample, squared error, worst 5%)
    ec = pd.read_csv(ROB / "error_concentration.csv")
    conc, worst_ec = {}, 0.0
    for m, p in {**ml, **fin}.items():
        sq = (p - y) ** 2
        conc[m] = float(np.sort(sq)[::-1][:51].sum() / sq.sum())
        a = ec[(ec.model == m) & (ec.loss.isin(["se", "squared"])) & (ec.worst_pct == 5)]
        if len(a):
            worst_ec = max(worst_ec, abs(conc[m] - a.loss_fraction.iloc[0]))
    lb["worst5pct_sq_share"] = lb.model_id.map(conc)
    checks["error_concentration_vs_archived_max_abs"] = worst_ec
    checks["error_concentration_models_archived"] = int(ec[ec.loss.isin(["se", "squared"]) & (ec.worst_pct == 5)].model.nunique())

    # ---------------------------------------------------------------- physics evidence (archived ML matrix + F4 arms)
    pam = pd.read_csv(CON / "physics_augmentation_matrix.csv")
    pam = pam.assign(stream="ML (D0-D6)", provenance="archived aggregate (physics_augmentation_matrix.csv)")
    b4 = lb.set_index("model_id").loc["B4_GARCH11_N"]
    f4rows = []
    for m in ("GX-H", "GX-PE", "GX-D", "GX-RV", "GX-ALL"):
        r = lb.set_index("model_id").loc[m]
        f4rows.append({"family_policy": "GARCH-X/F4 (prespecified)", "augmentation": m, "baseline": "B4_GARCH11_N",
                       "model_id": m, "status": "evaluated", **{f"{c}_pct": 100 * (r[c] / b4[c] - 1) for c in ("rmse", "mae", "qlike")},
                       "stream": "finance", "provenance": "computed from finance ledger (descriptive; F4 72-test family: 0 rejections)"})
    pe = pd.concat([pam, pd.DataFrame(f4rows)], ignore_index=True)

    # ---------------------------------------------------------------- D5 subsection (archived), F5 summary (archived)
    d5dm = pd.read_csv(DLT / "d5_dm.csv")
    d5 = {"scores": {g: {c: float(lb.set_index("model_id").loc[f"D5/{g}", c]) for c in ("rmse", "mae", "qlike")}
                     for g in ("P1", "P2", "P3", "P4", "P5")},
          "p4_vs_p3_archived_dm": d5dm[d5dm.group == "P3"].to_dict(orient="records"),
          "p4_vs_p2_archived_dm_holm_rejections": d5dm[(d5dm.group == "P2") & (d5dm.p_holm < 0.05)].to_dict(orient="records"),
          "note": "P3 is the matched comparator for P4's structural-regularisation benefit (amendment 3). d = loss(P4) - loss(group)."}
    f5 = json.loads((FIN / "f5_results.json").read_text(encoding="utf-8"))

    checks["all_pass"] = bool(checks["finance_ledgers_reproduce_json"] and checks["regime_table_coverage"]["all_71_models_in_all_4"])
    lb.to_csv(FIN / "f7_leaderboard.csv", index=False, float_format="%.10g")
    pd.DataFrame(frows).to_csv(FIN / "f7_folds.csv", index=False, float_format="%.10g")
    reg.to_csv(FIN / "f7_regimes.csv", index=False, float_format="%.10g")
    pe.to_csv(FIN / "f7_physics_evidence.csv", index=False, float_format="%.10g")
    res = {"checks": checks, "panel": PANEL, "counts": {"ml": 71, "finance": 20, "panel_ml": 14, "panel_finance": 8},
           "d5": d5, "f5_risk_separate": {k: f5[k] for k in f5 if k in ("results", "descriptive_vs_B4")},
           "membership": json.loads((FIN / "f7_membership_verification.json").read_text(encoding="utf-8"))["all_checks_pass"]}
    (FIN / "f7_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(checks, indent=1, default=float))


if __name__ == "__main__":
    main()

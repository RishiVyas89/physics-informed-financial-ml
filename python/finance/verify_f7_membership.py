"""F7 step 3: independent per-origin regime-membership verification (no fitting, no forecasting, no tests).

Two kinds of check are kept apart:
  A. Reconstruction: memberships recomputed here from the hash-verified snapshot and the audited folds, under
     the D4 rule (outer training rows after iloc[19:]) and the D5 rule (full eligible outer training rows).
  B. Direct agreement with archived labels: the regime/extreme columns embedded in Researcher 1's private
     D2-D5 forecast archives (the original per-origin membership records), compared origin by origin with A.
Archives are read only after their SHA-256 matches the supplement manifest / committed reproducibility records.
Writes aggregate results only: results/tables/finance/f7_membership_verification.json (no dates, no per-origin rows).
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

SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
SNAPSHOT_SHA = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29"
DL = ROOT / "results" / "tables" / "deep_learning" / "private"
ARCHIVES = {  # SHA-256 from SHA256_MANIFEST.csv (historical = current); D3/D4 also in committed d3/d4_reproducibility.json
    "D2": (DL / "d2" / "forecasts.csv", "10a3142f0d88b094d46ff79408a7e52ec55ae231aff5b35c8d823659119bf596", ["phase", "model"]),
    "D3": (DL / "d3" / "forecasts.csv", "9abbb39de3a670f618904e04987f3cdea88e4ee7bf89c0e237c14c9310eb8207", []),
    "D4": (DL / "d4" / "forecasts.csv", "81b7e8ad6d9c20bff4eae218ff0a25814d0d9a36acbea05d7a0bfe9d94128d35", ["phase", "group"]),
    "D5": (DL / "d5" / "forecasts.csv", "62994f3c145d795d72d88f4673a077887b86c50c107dba8f0d7a4a8a078bc07f", ["group"]),
}
RULE_OF = {"D2": "D5_rule", "D3": "D5_rule", "D4": "D4_rule", "D5": "D5_rule"}
OUT = ROOT / "results" / "tables" / "finance" / "f7_membership_verification.json"


def reconstruct(matched, folds, target, skip):
    zone, extreme, pos, thr = [], [], [], []
    for f, train, score, _, _ in folds(matched):
        train = train.iloc[skip:]
        lo, hi = train.RV22_past.quantile([1 / 3, 2 / 3])
        top = train[target].quantile(.95)
        zone.extend(np.select([score.RV22_past <= lo, score.RV22_past <= hi], ["low", "medium"], default="high"))
        extreme.extend(score[target].to_numpy() >= top)
        pos.extend(score.session_position.to_numpy())
        thr.append({"fold": int(f), "train_n": int(len(train)), "low_ceiling": float(lo), "medium_ceiling": float(hi),
                    "retrospective_cutoff": float(top)})
    return pd.DataFrame({"session_position": pos, "regime": zone, "extreme": extreme}).set_index("session_position"), thr


def main():
    if sha256(SNAPSHOT) != SNAPSHOT_SHA:
        raise SystemExit("snapshot checksum mismatch")
    from walk_forward_xgboost import load_matched_data, TARGET
    from evaluate_xgboost_physics import folds
    matched = load_matched_data()
    rules = {"D4_rule": reconstruct(matched, folds, TARGET, 19), "D5_rule": reconstruct(matched, folds, TARGET, 0)}
    out = {"kind_A_reconstruction": {}, "kind_B_archived_label_agreement": {}, "archive_sha256_verified": {}}
    for name, (lab, thr) in rules.items():
        out["kind_A_reconstruction"][name] = {
            "thresholds": thr, "counts": {g: int((lab.regime == g).sum()) for g in ("low", "medium", "high")},
            "extreme": int(lab.extreme.sum())}
    # D4-rule reconstruction vs the committed D6-C threshold table and the F6 labels
    tracked = pd.read_csv(ROOT / "results" / "tables" / "robustness" / "regime_thresholds.csv")
    out["kind_A_reconstruction"]["D4_rule_thresholds_vs_committed_d6c_max_abs"] = float(max(
        abs(tracked.loc[tracked.fold == t["fold"], c].item() - t[c])
        for t in rules["D4_rule"][1] for c in ("low_ceiling", "medium_ceiling", "retrospective_cutoff")))
    f6 = pd.read_csv(ROOT / "results" / "tables" / "finance" / "private" / "f6_origin_regimes.csv").set_index("session_position")
    d4lab = rules["D4_rule"][0].loc[f6.index]
    out["kind_A_reconstruction"]["D4_rule_equals_F6_labels"] = bool(
        (d4lab.regime.to_numpy() == f6.regime.to_numpy()).all() and (d4lab.extreme.to_numpy() == f6.retrospective_extreme.to_numpy()).all())
    d4l, d5l = rules["D4_rule"][0], rules["D5_rule"][0]
    out["kind_A_reconstruction"]["D4_vs_D5_rule"] = {
        "regime_disagreements": int((d4l.regime != d5l.regime).sum()),
        "transitions": {f"{a}->{b}": int(((d4l.regime == a) & (d5l.regime == b)).sum())
                        for a in ("low", "medium", "high") for b in ("low", "medium", "high") if a != b
                        and ((d4l.regime == a) & (d5l.regime == b)).any()},
        "extreme_disagreements": int((d4l.extreme != d5l.extreme).sum())}

    target = matched.set_index("session_position")[TARGET]
    for ph, (path, sha, keys) in ARCHIVES.items():
        if sha256(path) != sha:
            raise SystemExit(f"{ph} archive checksum mismatch: not parsed")
        out["archive_sha256_verified"][ph] = sha
        a = pd.read_csv(path, float_precision="round_trip")
        per = a.groupby("session_position")
        consistent = bool((per.regime.nunique() == 1).all() and (per.extreme.nunique() == 1).all())
        first = per.first()
        assert len(first) == 1008
        ref = rules[RULE_OF[ph]][0].loc[first.index]
        other = rules["D5_rule" if RULE_OF[ph] == "D4_rule" else "D4_rule"][0].loc[first.index]
        n_series = int(a.groupby(keys).ngroups) if keys else 1
        out["kind_B_archived_label_agreement"][ph] = {
            "rows": int(len(a)), "series": n_series, "labels_identical_across_series": consistent,
            "target_bitwise_equal_snapshot": bool((a.actual.to_numpy() == target.loc[a.session_position].to_numpy()).all()),
            "archived_counts": {g: int((first.regime == g).sum()) for g in ("low", "medium", "high")},
            "archived_extreme": int(first.extreme.astype(bool).sum()),
            "matched_rule": RULE_OF[ph],
            "regime_agreement_with_matched_rule": f"{int((first.regime == ref.regime).sum())}/1008",
            "extreme_agreement_with_matched_rule": f"{int((first.extreme.astype(bool) == ref.extreme).sum())}/1008",
            "regime_agreement_with_other_rule": f"{int((first.regime == other.regime).sum())}/1008",
        }
    out["not_available"] = [
        "Independent historical membership references outside the forecast archives (for example dated D6-C membership "
        "records): Researcher 1 is checking whether they exist. Kind B therefore compares with the labels embedded in "
        "the archives, which are the original per-origin records but not an independent second source.",
        "The original per-origin XGBoost physics archives (results/tables/xgboost/physics/predictions.csv, "
        "fixed_predictions.csv): not in this checkout; Researcher 1 is checking availability. XGBoost regime statistics "
        "remain archived aggregates (robustness/regimes.csv).",
        "Ridge physics configurations E1-E5: no per-origin archive in the handoffs; archived aggregates only.",
    ]
    ok = all(v["labels_identical_across_series"] and v["target_bitwise_equal_snapshot"]
             and v["regime_agreement_with_matched_rule"] == "1008/1008" and v["extreme_agreement_with_matched_rule"] == "1008/1008"
             for v in out["kind_B_archived_label_agreement"].values()) and out["kind_A_reconstruction"]["D4_rule_equals_F6_labels"]
    out["all_checks_pass"] = bool(ok)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""F0 data verification for the finance stream (read-only; fits no model).

Checks the approved development snapshot and the restored private forecast archives
against the frozen fold protocol. Reuses the audited loader and fold generator, so it
runs in the original research environment (.venv has scikit-learn and xgboost):

    .venv\\Scripts\\python.exe python/finance/verify_f0_data.py

Writes only aggregate results (counts, positions, maximum deviations and pooled
scores) to results/tables/finance/f0_data_verification.json. No dates, prices,
returns or per-origin values are written. Exit code 1 on any failed check.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
SHA = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29"
OUT = ROOT / "results" / "tables" / "finance" / "f0_data_verification.json"
FLOOR = 1e-6
EXPECTED_POOLED = {  # brief / D6 registry values, 6 decimals
    "Ridge E0": (0.014593, 0.008342, 0.839942),
    "XGB X0 fixed": (0.016413, 0.008632, 0.707559),
    "XGB X1 tuned": (0.016437, 0.008622, 0.749262),
    "MLP D1 ensemble": (0.016340, 0.009127, 0.653591),
}
RESULTS: dict = {}
FAIL: list[str] = []


def check(name, ok, **info):
    RESULTS[name] = {"pass": bool(ok), **{k: _plain(v) for k, v in info.items()}}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " + ", ".join(f"{k}={v}" for k, v in RESULTS[name].items() if k != "pass"))
    if not ok:
        FAIL.append(name)


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in list(v)]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def scores(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    e = pred - actual
    q = (actual / np.maximum(pred, FLOOR)) ** 2
    return (float(np.sqrt(np.mean(e**2))), float(np.mean(np.abs(e))), float(np.mean(q - np.log(q) - 1)),
            int(np.sum(pred < FLOOR)))


def main():
    # 1. Checksum before parsing.
    digest = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    check("snapshot_sha256", digest == SHA, sha256=digest)
    if digest != SHA:
        return finish()

    # Import the audited loader/folds only after the checksum is confirmed.
    from walk_forward_xgboost import load_matched_data, load_ridge_reference, verify_alignment, TARGET
    from evaluate_xgboost_physics import folds

    raw = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    check("shape_and_columns", raw.shape == (2990, 28) and {"Date", "Close", "r", "RV5_past", "RV5_target",
                                                           "split"} <= set(raw.columns), shape=raw.shape)
    check("dates_unique_increasing_cutoff", raw.Date.is_unique and raw.Date.is_monotonic_increasing
          and raw.Date.max() == pd.Timestamp("2023-03-21"))
    check("split_labels", raw.split.value_counts().to_dict() == {"train": 2429, "val": 556, "purged": 5},
          counts=raw.split.value_counts().to_dict())
    purged = np.flatnonzero(raw.split.eq("purged").to_numpy())
    check("purge_rows_contiguous", np.all(np.diff(purged) == 1), positions=purged)

    # 2. Return series: finite, equals log price change, consecutive-session identities.
    r, close = raw.r.to_numpy(), raw.Close.to_numpy()
    check("returns_finite_all_rows", bool(np.isfinite(r).all()), nan_count=int(np.isnan(r).sum()))
    check("close_positive_finite", bool(np.isfinite(close).all() and (close > 0).all()))
    dlog = np.diff(np.log(close))
    check("r_equals_log_close_diff", np.max(np.abs(r[1:] - dlog)) < 1e-12, max_abs=np.max(np.abs(r[1:] - dlog)))
    rv5 = np.sqrt(pd.Series(r**2).rolling(5).sum().to_numpy())
    dev = np.nanmax(np.abs(rv5[4:] - raw.RV5_past.to_numpy()[4:]))
    check("rv5_past_identity_p_ge_4", dev < 1e-12, max_abs=dev)
    tgt = raw.RV5_target.to_numpy()
    d5 = np.max(np.abs(tgt[:-5] - raw.RV5_past.to_numpy()[5:]))
    check("rv5_target_identity_p_le_2984", d5 < 1e-12, max_abs=d5,
          unverifiable_terminal_targets=5)
    gaps = raw.Date.diff().dt.days.iloc[1:].value_counts().sort_index()
    check("calendar_gaps_tabulated", int(gaps.index.max()) <= 5, gap_days_counts=gaps.to_dict(),
          note="1 = weekday, 3 = weekend, 2/4/5 = holiday-adjacent; nothing bridged")

    # 3. Matched sample and folds via the audited functions.
    matched = load_matched_data()  # asserts 2502 rows, 1946/556, shape, cutoff
    check("matched_sample", len(matched) == 2502, first_matched_position=int(matched.session_position.iloc[0]),
          pre_matched_return_sessions=int(matched.session_position.iloc[0]))
    fold_rows, origins = [], []
    for f, train, score, inner, val in folds(matched):
        pT = int(train.session_position.iloc[-1])
        fold_rows.append(dict(fold=f, inner_train=len(inner), inner_val=len(val), outer_train=len(train),
                              score=len(score), score_first_pos=int(score.session_position.iloc[0]),
                              score_last_pos=int(score.session_position.iloc[-1]),
                              last_train_pos=pT, estimation_end_pos=pT + 5,
                              sessions_between_last_train_and_first_score=int(score.session_position.iloc[0]) - pT,
                              score_position_gaps=int(np.sum(np.diff(score.session_position) != 1)),
                              score_missing_sessions=int(score.session_position.iloc[-1]
                                                         - score.session_position.iloc[0] + 1 - len(score))))
        origins.append(score.assign(fold=f))
    origins = pd.concat(origins, ignore_index=True)
    fd = pd.DataFrame(fold_rows)
    expected = dict(inner_train=[1232, 1484, 1736, 1988], inner_val=[252] * 4,
                    outer_train=[1489, 1741, 1993, 2245], score=[252] * 4,
                    score_first_pos=[1977, 2229, 2486, 2738], score_last_pos=[2228, 2485, 2737, 2989])
    ok = all(fd[k].tolist() == v for k, v in expected.items())
    check("fold_sizes_and_positions", ok, folds=fd.to_dict(orient="records"))
    check("estimation_window_precedes_scoring", bool((fd.estimation_end_pos < fd.score_first_pos).all()))
    span = np.arange(int(matched.session_position.iloc[0]), 2990)
    check("returns_finite_over_state_span", bool(np.isfinite(r[span]).all()), span_positions=[span[0], span[-1]])

    # 4. Reference alignment and score reproduction.
    keys = origins[["Date", "fold", TARGET]].rename(columns={TARGET: "actual"}).reset_index(drop=True)
    pooled = {}

    def align(name, frame, pred_col="prediction"):
        frame = frame.sort_values("Date").reset_index(drop=True)
        same = (len(frame) == 1008 and frame.Date.equals(keys.Date)
                and np.array_equal(frame.fold.to_numpy(), keys.fold.to_numpy()))
        tdev = float(np.max(np.abs(frame.actual.to_numpy() - keys.actual.to_numpy()))) if same else float("nan")
        s = scores(keys.actual, frame[pred_col])
        pooled[name] = s
        exp = EXPECTED_POOLED.get(name)
        rep = exp is None or all(abs(a - b) < 5e-7 for a, b in zip(s[:3], exp))
        check(f"align_{name.replace(' ', '_')}", same and tdev <= 5e-16 and rep, rows=len(frame),
              max_target_dev=tdev, rmse=s[0], mae=s[1], qlike=s[2], floor_hits=s[3])
        return frame

    ridge = load_ridge_reference()
    align("Ridge E0", ridge)
    xgb = ROOT / "results" / "tables" / "xgboost"
    x0 = align("XGB X0 fixed", pd.read_csv(xgb / "xgb_fixed_predictions.csv", parse_dates=["Date"],
                                           float_precision="round_trip"))
    verify_alignment(x0, ridge)
    align("XGB X1 tuned", pd.read_csv(xgb / "xgb_tuned_predictions.csv", parse_dates=["Date"],
                                      float_precision="round_trip"))
    for fname in ("predictions.csv", "fixed_predictions.csv"):
        panel = pd.read_csv(xgb / "physics" / fname, parse_dates=["Date"], float_precision="round_trip")
        for m, g in panel.groupby("model", sort=False):
            align(f"XGB physics {'tuned' if fname == 'predictions.csv' else 'fixed'} {m}", g)

    d1 = pd.concat([pd.read_csv(ROOT / "results" / "tables" / "deep_learning" / "private" / "d1" / f"fold{k}_forecasts.csv",
                                parse_dates=["Date"], float_precision="round_trip") for k in range(1, 5)],
                   ignore_index=True)
    seeds = ["42", "123", "2026", "31415", "27182"]
    ens_dev = float(np.max(np.abs(d1[seeds].mean(axis=1) - d1.ensemble)))
    pos_ok = np.array_equal(d1.sort_values("Date").session_position.to_numpy(), origins.session_position.to_numpy())
    check("mlp_ensemble_is_seed_mean_and_positions", ens_dev < 1e-15 and pos_ok, max_dev=ens_dev)
    align("MLP D1 ensemble", d1, pred_col="ensemble")

    tracked = pd.read_csv(ROOT / "results" / "tables" / "deep_learning" / "d1_pooled_scores.csv")
    tmap = {"Ridge": "Ridge E0", "XGB fixed": "XGB X0 fixed", "XGB tuned": "XGB X1 tuned", "MLP": "MLP D1 ensemble"}
    dev = max(abs(row[m] - pooled[tmap[row.model]][i]) for _, row in tracked.iterrows()
              for i, m in enumerate(["rmse", "mae", "qlike"]))
    check("pooled_scores_match_tracked_d1_table", dev < 1e-12, max_abs_dev=dev)

    # 5. Retrospective extreme subset (descriptive count against the archived 140).
    counts = {}
    for rule, skip in (("all_outer_train", 0), ("drop_first_19_outer_train_origins", 19)):
        n = 0
        for f, train, score, inner, val in folds(matched):
            thr = np.quantile(train[TARGET].to_numpy()[skip:], 0.95)
            n += int((score[TARGET] >= thr).sum())
        counts[rule] = n
    check("extreme_subset_count", 140 in counts.values(), counts=counts,
          note="archived D4/D5 rule gives 140; F6 will reuse the archived definition")
    return finish()


def finish():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": {"snapshot_sha256": SHA, "content": "aggregate checks only; no dated or "
                                        "per-origin values", "failures": FAIL}, "checks": RESULTS}, indent=2),
                   encoding="utf-8")
    print(f"\n{len(RESULTS) - len(FAIL)}/{len(RESULTS)} checks passed -> {OUT.relative_to(ROOT)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

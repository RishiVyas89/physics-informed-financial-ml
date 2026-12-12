"""Synthesis tables for joint review (no fitting, no forecasting, no tests).

Reads only existing aggregate outputs and, for checksums, the private ledgers (bytes only, never parsed here).
Writes:
    results/tables/finance/synthesis_leaderboard_5day.csv   finance F2-F4 + the 71 aligned ML configurations, 1,008 origins
    results/tables/finance/synthesis_regimes.csv            best model per regime and loss, by stream (F6 + D6-C tables)
    results/tables/finance/finance_inventory.csv            every finance-stream file: role, bytes, SHA-256
    results/tables/finance/finance_private_ledgers.csv      private ledgers: bytes, SHA-256, rows, columns (schema only)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"
PRIVATE = TAB / "private"
OUTPUTS = ["synthesis_leaderboard_5day.csv", "synthesis_regimes.csv", "finance_inventory.csv", "finance_private_ledgers.csv"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def leaderboard():
    f2 = json.loads((TAB / "f2_results.json").read_text(encoding="utf-8"))["scores"]
    f3 = json.loads((TAB / "f3_results.json").read_text(encoding="utf-8"))["scores"]
    f4 = json.loads((TAB / "f4_results.json").read_text(encoding="utf-8"))["scores"]
    rows = []
    for src, scores, keys in [
        ("F2", f2, [f"{m}|M|primary" for m in ("B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N")]),
        ("F3", f3, [f"{m}|M|primary" for m in ("A1_GARCH11_t", "A2_GJR111_N", "A3_GJR111_t", "A4_EGARCH111_N",
                                                "A5_EGARCH111_GED", "F3_selected")]),
        ("F4", f4, [f"{a}|primary" for a in ("GX-H", "GX-PE", "GX-D", "GX-RV", "GX-ALL", "GX-ALL-noH", "GX-ALL-noPE",
                                             "GX-ALL-noD", "GX-selected")])]:
        for k in keys:
            p = scores[k]["pooled"]
            assert p["n"] == 1008
            rows.append({"stream": "finance", "phase": src, "model_id": k.split("|")[0], "n": 1008,
                         "rmse": p["rmse"], "mae": p["mae"], "qlike": p["qlike"],
                         "mapping": "sqrt(sum_h E[sigma2_{t+h}|F_t]) (variance-consistent)",
                         "estimand_note": "conditional variance model; square root of expected 5-session variance"})
    m = pd.read_csv(ROOT / "results" / "tables" / "consolidated" / "master_scores.csv")
    m = m[(m.fold == 0) & (m.score_population == "development-1008")]
    assert len(m) == 71
    for _, r in m.iterrows():
        rows.append({"stream": "ML (D0-D6)", "phase": r.model_id.split("/")[0], "model_id": r.model_id, "n": int(r.n),
                     "rmse": r.rmse, "mae": r.mae, "qlike": r.qlike,
                     "mapping": "direct volatility forecast (archived)",
                     "estimand_note": "trained on the volatility target (squared error unless stated in the ML registry)"})
    df = pd.DataFrame(rows)
    for c in ("rmse", "mae", "qlike"):
        df[f"{c}_rank"] = df[c].rank(method="min").astype(int)
    return df.sort_values("qlike_rank")


def regimes():
    f6 = json.loads((TAB / "f6_results.json").read_text(encoding="utf-8"))["performance_by_regime"]
    rob = pd.read_csv(ROOT / "results" / "tables" / "robustness" / "regimes.csv")
    rows = []
    names = {"low": "low", "medium": "medium", "high": "high", "retrospective_extreme": "retrospective_extreme"}
    for g in names:
        fin = {m: v for m, v in f6[g].items() if m not in ("Ridge E0", "MLP D1 ensemble")}
        ml = rob[rob.regime == g]
        for metric in ("rmse", "mae", "qlike"):
            fm = min(fin, key=lambda m: fin[m][metric])
            mr = ml.loc[ml[metric].idxmin()]
            rows.append({"regime": g, "observable_at_origin": g != "retrospective_extreme", "metric": metric,
                         "n": fin[fm]["n"], "best_finance_model": fm, "best_finance_value": fin[fm][metric],
                         "B4_value": fin["B4_GARCH11_N"][metric], "best_ml_model": mr.model, "best_ml_value": mr[metric],
                         "ml_models_in_table": int(len(ml))})
    return pd.DataFrame(rows)


ROLE = [("python/finance/test_", "synthetic validation"), ("python/finance/run_", "real-data run"),
        ("python/finance/compare_", "cross-check (Python vs Mathematica)"), ("python/finance/verify_", "data/timing verification"),
        ("python/finance/build_", "synthesis tables (pre-plan draft)"), ("python/finance/make_", "figures (aggregate only)"), ("python/finance/f_protocol", "frozen protocol"),
        ("python/finance/", "model/library code"), ("mathematica/finance/", "Mathematica"),
        ("results/tables/finance/", "aggregate result (public)"), ("results/figures/finance/", "figure (aggregate)"),
        ("docs/finance/", "documentation"), ("requirements-finance.txt", "environment")]


def inventory():
    tracked = subprocess.run(["git", "ls-files", "python/finance", "mathematica/finance", "results/tables/finance",
                              "results/figures/finance", "docs/finance", "requirements-finance.txt"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    extra = [str(p.relative_to(ROOT)).replace("\\", "/") for d in ("python/finance", "docs/finance", "results/tables/finance")
             for p in (ROOT / d).glob("*") if p.is_file()]
    files = sorted({f for f in tracked + extra if not f.endswith(tuple(OUTPUTS[2:])) and "__pycache__" not in f
                    and "/private/" not in f})
    rows = []
    for f in files:
        p = ROOT / f
        role = next(r for pre, r in ROLE if f.startswith(pre))
        rows.append({"path": f, "role": role, "bytes": p.stat().st_size, "sha256": sha(p)})
    return pd.DataFrame(rows)


def private_ledgers():
    rows = []
    for p in sorted(PRIVATE.glob("*")):
        if subprocess.run(["git", "check-ignore", "-q", str(p)], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{p} is not git-ignored")
        row = {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)}
        if p.suffix == ".csv":
            head = pd.read_csv(p, nrows=0)
            row["rows"] = sum(1 for _ in p.open(encoding="utf-8")) - 1
            row["columns"] = len(head.columns)
            row["key_columns"] = "|".join(c for c in head.columns if "|" not in c)
            row["value_column_pattern"] = sorted({"|".join("<model>" if i == 0 else part for i, part in enumerate(c.split("|")))
                                                  for c in head.columns if "|" in c})
            row["value_column_pattern"] = "; ".join(row["value_column_pattern"])
        else:
            row["rows"] = None
            row["columns"] = None
            row["key_columns"] = "JSON"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    leaderboard().to_csv(TAB / OUTPUTS[0], index=False, float_format="%.10g")
    regimes().to_csv(TAB / OUTPUTS[1], index=False, float_format="%.10g")
    inventory().to_csv(TAB / OUTPUTS[2], index=False)
    private_ledgers().to_csv(TAB / OUTPUTS[3], index=False)
    print("written:", ", ".join(OUTPUTS))


if __name__ == "__main__":
    main()

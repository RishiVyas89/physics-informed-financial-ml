"""F4 pre-fit check: the actual timing of the 16 physics features in the development snapshot.

For every feature and a grid of rows p (positions 600..2989 every 20, plus the last row), recompute
the feature from the snapshot's own returns over two candidate windows:
    lag 0: r[p-w+1 .. p]   (window ends at the row's own session)
    lag 1: r[p-w   .. p-1] (window ends one session before the row)
using the project's feature functions with the builders' settings, and report which window
reproduces the stored value. Writes only aggregate counts and maximum deviations (no dates, no values).

No model is fitted; no target or loss is read.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from hurst_dfa import hurst  # noqa: E402
from permutation_entropy import permutation_entropy  # noqa: E402
from diffusion_scaling import diffusion_exponent  # noqa: E402

SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
SHA = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29"
OUT = ROOT / "results" / "tables" / "finance" / "f4_feature_timing.json"
SCALES = (1, 2, 4, 8, 16)          # build_diffusion_features.SCALES
TOL = 1e-10


def feature_fn(name):
    parts = name.split("_")
    if name.startswith("hurst_"):
        return lambda x: hurst(x)
    if name.startswith("pe_"):
        m = int(parts[-1][1:])
        return lambda x: permutation_entropy(x, order=m, delay=1, normalize=True)
    if name.startswith("diff_"):
        centered = parts[1] == "centered"
        return lambda x: diffusion_exponent(x, scales=SCALES, centered=centered)
    raise ValueError(name)


def main():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SHA:
        raise SystemExit("snapshot checksum mismatch: stop before parsing")
    df = pd.read_csv(SNAPSHOT, float_precision="round_trip")
    cols = [c for c in df.columns if c.startswith(("hurst_", "pe_", "diff_"))]
    assert len(cols) == 16
    r = df["r"].to_numpy(float)
    x_abs = np.abs(r)
    rows = sorted(set(range(600, len(df), 20)) | {len(df) - 1})
    out = {"snapshot_sha256_verified": True, "rows_checked": len(rows),
           "row_range": [rows[0], rows[-1]], "tolerance": TOL, "features": {}}
    for c in cols:
        w = int(c.split("_")[-2] if c.startswith("pe_") else c.split("_")[-1])
        base = x_abs if "_abs_r_" in c else r
        f = feature_fn(c)
        dev = {0: [], 1: []}
        for p in rows:
            stored = df[c].iat[p]
            dev[0].append(abs(f(base[p - w + 1:p + 1]) - stored))
            dev[1].append(abs(f(base[p - w:p]) - stored))
        d0, d1 = max(dev[0]), max(dev[1])
        lag = 1 if d1 <= TOL < d0 else (0 if d0 <= TOL < d1 else None)
        out["features"][c] = {"window": w, "series": "abs_r" if base is x_abs else "r",
                              "max_abs_dev_lag0": d0, "max_abs_dev_lag1": d1, "stored_lag": lag}
    lags = {c: v["stored_lag"] for c, v in out["features"].items()}
    out["summary"] = {fam: sorted({lags[c] for c in cols if c.startswith(fam)}, key=str)
                      for fam in ("hurst_", "pe_", "diff_")}
    out["all_identified"] = all(v is not None for v in lags.values())
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c, v in out["features"].items():
        print(f"{c:22s} lag0 {v['max_abs_dev_lag0']:.2e}  lag1 {v['max_abs_dev_lag1']:.2e}  -> stored lag {v['stored_lag']}")
    print("summary:", out["summary"])


if __name__ == "__main__":
    main()

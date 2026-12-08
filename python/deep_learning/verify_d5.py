"""Read only the approved snapshot and authorized reference archives. No estimators."""
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from verify_d4_design import references, OUT, ROOT
from verify_development import DATA_FILE, EXPECTED, TARGET, load_matched_data, folds
from structured_d5 import FEATURES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert digest(DATA_FILE) == EXPECTED
    data = load_matched_data()
    raw = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    assert raw.shape == (2990, 28) and len(data) == 2502
    r = raw.r
    check = [np.log(raw.Close).diff(), r.shift(), r.shift(2), r.abs(),
             r.pow(2).rolling(5).sum().pow(.5), r.pow(2).rolling(22).sum().pow(.5),
             r.rolling(20).std(), np.log(raw.Close / raw.Close.shift(10))]
    for col, expected in zip(FEATURES, check, strict=True):
        ok = expected.notna()
        np.testing.assert_allclose(raw.loc[ok, col], expected[ok], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(raw[TARGET][:-5], check[4].shift(-5)[:-5], atol=1e-12)
    assert np.isfinite(data[list(FEATURES) + [TARGET]]).all().all()
    blocks = []
    for f, train, score, inner, val in folds(data):
        assert (len(inner),len(train),len(val),len(score)) == (1232+252*(f-1),1489+252*(f-1),252,252)
        assert val.session_position.iloc[0]-inner.session_position.iloc[-1] == score.session_position.iloc[0]-train.session_position.iloc[-1] == 6
        blocks.append(score.assign(fold=f).rename(columns={TARGET:"actual"}))
    pooled = pd.concat(blocks, ignore_index=True)
    references(pooled)
    def align(frame):
        for col in ("Date","fold","actual","session_position"):
            np.testing.assert_array_equal(frame[col], pooled[col])
    def read(path):
        return pd.read_csv(path, parse_dates=["Date"], float_precision="round_trip")
    align(pd.concat([read(OUT/f"private/d1/fold{f}_forecasts.csv") for f in range(1,5)]))
    path = OUT/"private/d4/forecasts.csv"
    assert digest(path) == json.loads((OUT/"d4_reproducibility.json").read_bytes())["private_forecast_sha256"]
    align(read(path).query("group=='L1' and phase=='tuned'"))
    for env, name, key in [(".venv","original_environment","pip_freeze"),(".venv-dl","d0_manifest","installed")]:
        record = json.loads((OUT/f"{name}.json").read_bytes())
        assert subprocess.check_output([str(ROOT/env/"Scripts/python.exe"),"-m","pip","freeze","--all"],text=True).splitlines() == record[key]
        for file, sha in record.get("sha256", {}).items():
            assert digest(ROOT/file) == sha
    print("PASS 2990 x 28; 2502 matched; 1008 aligned; 2985 target reconstructions; eight causal definitions; both environments")


if __name__ == "__main__":
    main()

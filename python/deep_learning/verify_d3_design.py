"""Development-only eligibility audit. Publishes aggregate counts. No model fits."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from run_d1 import ROOT, OUT, load_protocol
from verify_development import DATA_FILE, EXPECTED, TARGET, load_matched_data, folds
from sequence_data import session_ordinals, windows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = json.loads(Path(__file__).with_name("d3_protocol.json").read_text())
    assert sha(DATA_FILE) == EXPECTED == config["dataset_sha256"]
    assert sha(Path(__file__).with_name("d1_protocol.json")) == config["d1_sha256"]
    data = pd.read_csv(DATA_FILE,parse_dates=["Date"])
    matched = load_matched_data()
    sessions = session_ordinals(data.Date)
    assert np.array_equal(sessions, np.arange(len(data)))
    features = load_protocol()["features"]
    assert features == config["features"]
    x = data[features].to_numpy()
    for lag in (1,2):
        np.testing.assert_allclose(data[f"r_lag{lag}"].iloc[lag:], data.r.iloc[:-lag],equal_nan=True)
    # Rolling checks omit only rows whose required pre-snapshot history is unavailable.
    returns = data.r
    definitions = {"abs_r": returns.abs(), "M10": returns.rolling(10).sum(),
                   "sigma20": returns.rolling(20).std(),
                   "RV5_past": returns.pow(2).rolling(5).sum().pow(.5),
                   "RV22_past": returns.pow(2).rolling(22).sum().pow(.5)}
    for name, expected in definitions.items():
        ok = expected.notna()
        np.testing.assert_allclose(data.loc[ok,name],expected[ok],rtol=1e-10,atol=1e-12)
    forward = returns.pow(2).rolling(5).sum().pow(.5).shift(-5)
    known = forward.notna() & data[TARGET].notna()
    np.testing.assert_allclose(data.loc[known,TARGET],forward[known],rtol=1e-10,atol=1e-12)
    maps, summary = {}, []
    private = OUT/"private/d3"
    subprocess.run(["git","check-ignore","-q",str((private/"maps.npz").relative_to(ROOT))],check=True)
    private.mkdir(exist_ok=True,parents=True)
    for f, train, score, inner, val in folds(matched):
        for left,right in [(train,score),(inner,val)]:
            assert sessions[left.session_position.iloc[-1]]+5 < sessions[right.session_position.iloc[0]]
        for partition,frame in [("inner_train",inner),("inner_validation",val),("outer_train",train),("outer_score",score)]:
            origins = frame.session_position.to_numpy()
            assert np.array_equal(data.Date.iloc[origins].to_numpy(),frame.Date.to_numpy())
            built = {n: windows(x,sessions,origins,n) for n in (5,20)}
            common = np.logical_and.reduce([reason=="eligible" for _,reason in built.values()])
            row = dict(fold=f,partition=partition,original=len(origins),common=int(common.sum()))
            for n,(idx,reason) in built.items():
                row[f"eligible_{n}"] = int((reason=="eligible").sum())
                for code in ("history","session_gap","nonfinite"):
                    row[f"{code}_{n}"] = int((reason==code).sum())
                accepted = idx[common]
                row[f"context_{n}"] = len(np.unique(accepted))
                maps[f"fold{f}_{partition}_{n}"] = accepted
            summary.append(row)
        reference = pd.read_csv(OUT/"private/d1"/f"fold{f}_forecasts.csv",parse_dates=["Date"],float_precision="round_trip")
        assert np.array_equal(reference.Date.to_numpy(),score.Date.to_numpy())
        assert np.array_equal(reference.session_position,score.session_position)
        assert np.array_equal(reference.actual,score[TARGET])
    np.savez_compressed(private/"maps.npz",**maps)
    pd.DataFrame(summary).to_csv(OUT/"d3_eligibility.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__":
    main()

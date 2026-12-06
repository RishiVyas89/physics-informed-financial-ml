"""Frozen D2 feature ablations and transactional, per-fit resume."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import torch

from evaluate_d1 import read
from mlp import build, configure, fit, predict, preprocess, rank, rmse, tensor
from run_d1 import ROOT, OUT, PROTOCOL, load_protocol
from verify_development import DATA_FILE, TARGET, folds, load_matched_data, verify_alignment

FROZEN = OUT / "d2_protocol.json"
PRIVATE = OUT / "private/d2"
DB = PRIVATE / "fits.sqlite3"
COUNTS = (8, 12, 10, 16, 12, 12, 10, 14, 16, 24)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters(width, hidden):
    return sum((a+1)*b for a,b in zip([width,*hidden],[*hidden,1],strict=True))


def grids(columns, protocol):
    return [dict(g, parameters=parameters(len(columns),g["hidden"])) for g in protocol["grid"]]


def inherited(grid, archived, protocol):
    winner = grid[archived["winner"]["id"]-1]
    assert all(winner[k]==archived["winner"][k] for k in winner if k!="parameters")
    assert len(archived["epochs"])==len(protocol["seeds"])
    return winner,dict(zip(protocol["seeds"],archived["epochs"],strict=True))


def context():
    freeze=json.loads(FROZEN.read_text())
    protocol=load_protocol()
    expected=freeze["reference_commit"]
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()==expected
    assert not subprocess.check_output(["git","diff","HEAD","--name-only"],cwd=ROOT)
    assert sys.version_info[:3]==(3,14,6) and torch.__version__=="2.15.0+cpu"
    assert Path(sys.prefix).resolve()==(ROOT/".venv-dl").resolve()
    installed=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).splitlines()
    assert installed==json.loads((OUT/"d0_manifest.json").read_text())["installed"]
    assert digest(PROTOCOL)==freeze["d1_protocol_sha256"]
    assert digest(DATA_FILE)==freeze["dataset_sha256"]
    feature_path=ROOT/"results/tables/xgboost/physics/features.json"
    assert digest(feature_path)==freeze["feature_sha256"]
    raw=json.loads(feature_path.read_text())
    assert freeze["features"]=={f"M{i}":raw[f"X{i}"] for i in range(1,11)}
    assert tuple(map(len,freeze["features"].values()))==COUNTS
    assert freeze["features"]["M1"]==protocol["features"] and freeze["seeds"]==protocol["seeds"]
    assert all(digest(ROOT/p)==h for p,h in freeze["reference_sha256"].items())
    sources=[Path(__file__),*Path(__file__).parent.glob("*.py"),
             *[ROOT/"python"/s for s in ("evaluate_xgboost_physics.py","walk_forward_xgboost.py","metrics.py")]]
    # Analysis scripts do not define the fitting protocol.
    sources=[s for s in sources if s.name in {"run_d2.py","mlp.py","run_d1.py","verify_development.py",
        "evaluate_xgboost_physics.py","walk_forward_xgboost.py","metrics.py"}]
    signature=dict(protocol=digest(FROZEN),packages=installed,python=sys.version,
                   code={s.name:digest(s) for s in sources},
                   thread_environment={key:os.environ.get(key) for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED")})
    return freeze,protocol,json.dumps(signature,sort_keys=True)


def database(path, signature):
    conn=sqlite3.connect(path)
    conn.execute("PRAGMA synchronous=FULL")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS fits (phase TEXT, model TEXT, fold INTEGER, candidate INTEGER, seed INTEGER,"
                     " payload BLOB NOT NULL, PRIMARY KEY (phase, model, fold, candidate, seed))")
        conn.execute("INSERT OR IGNORE INTO manifest VALUES (1, ?)",(signature,))
    if conn.execute("SELECT fingerprint FROM manifest").fetchone()[0]!=signature:
        conn.close()
        raise ValueError("D2 resume fingerprint mismatch")
    return conn


def cached(conn,key,compute=None):
    row=conn.execute("SELECT payload FROM fits WHERE (phase,model,fold,candidate,seed)=(?,?,?,?,?)",key).fetchone()
    if row:
        return torch.load(io.BytesIO(row[0]),weights_only=True)
    if compute is None:
        raise KeyError(key)
    result=compute()
    buffer=io.BytesIO()
    torch.save(result,buffer)
    with conn:
        conn.execute("INSERT INTO fits VALUES (?,?,?,?,?,?)",(*key,buffer.getvalue()))
    return result


def execute(x,y,prep,candidate,seed,protocol,evaluation,epochs=None):
    ex,ey=evaluation
    inner=epochs is None
    network,history,stats=fit(x,y,prep,candidate,seed,protocol,
                             validation=evaluation if inner else None,epochs=epochs)
    prediction=predict(network,tensor(prep[0],ex),prep[1])
    assert np.isfinite(prediction).all()
    result=dict(prediction=torch.from_numpy(prediction),history=history,stats=stats)
    if not inner:
        result.update(weights=network.state_dict(),mean=torch.from_numpy(prep[0].mean_),
                      scale=torch.from_numpy(prep[0].scale_),target_scale=prep[1])
    return result


def run_group(conn,model,fold,columns,parts,protocol,replay=False):
    train,score,inner,val=parts
    def xy(rows):
        return rows[columns].to_numpy(),rows[TARGET].to_numpy()
    a,b,c,d=map(xy,(train,score,inner,val))
    archived=json.loads((OUT/"private/d1"/f"fold{fold}_selected.json").read_text())
    grid=grids(columns,protocol)
    selected,controlled=inherited(grid,archived,protocol)
    configs=[]
    inner_prep=preprocess(*c)
    for candidate in grid:
        records=[]
        for seed in protocol["seeds"]:
            key=("inner",model,fold,candidate["id"],seed)
            records.append(cached(conn,key,None if replay else lambda:execute(*c,inner_prep,candidate,seed,protocol,d)))
        combined=np.stack([r["prediction"].numpy() for r in records]).mean(axis=0)
        configs.append(dict(candidate,ensemble_rmse=rmse(d[1],combined),
                            epochs={seed:r["stats"]["best_epoch"] for seed,r in zip(protocol["seeds"],records,strict=True)}))
    best=rank(configs)[0]
    outer_prep=preprocess(*a)
    for phase,candidate,epochs in [("tuned",best,best["epochs"]),("controlled",selected,controlled)]:
        for seed,epoch in epochs.items():
            key=(phase,model,fold,candidate["id"],seed)
            fn=lambda:execute(*a,outer_prep,candidate,seed,protocol,(b[0],None),epoch)
            entry=cached(conn,key,None if replay else fn)
            if replay and fold==1 and seed==42:
                same(fn(),entry)
    if replay and fold==1:
        seed=42
        same(execute(*c,inner_prep,best,seed,protocol,d),cached(conn,("inner",model,fold,best["id"],seed)))


def same(actual,expected):
    assert actual["history"]==expected["history"]
    assert {k:v for k,v in actual["stats"].items() if k!="seconds"}=={
        k:v for k,v in expected["stats"].items() if k!="seconds"}
    for field in ("prediction","mean","scale"):
        if field in actual:
            assert torch.equal(actual[field],expected[field])
    if "weights" in actual:
        assert actual["target_scale"]==expected["target_scale"]
        assert all(torch.equal(v,expected["weights"][k]) for k,v in actual["weights"].items())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    options=parser.parse_args()
    freeze,protocol,signature=context()
    import msvcrt
    PRIVATE.mkdir(parents=True,exist_ok=True)
    configure(protocol)
    with (PRIVATE/"runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        conn=database(DB,signature)
        for fold,*parts in folds(load_matched_data()):
            ref=read(OUT/"private/d1"/f"fold{fold}_forecasts.csv")
            from pandas import to_datetime
            ref.Date=to_datetime(ref.Date)
            score=parts[1].rename(columns={TARGET:"actual"}).assign(fold=fold).reset_index(drop=True)
            verify_alignment(ref,score)
            np.testing.assert_array_equal(ref.actual,score.actual)
            for model,columns in list(freeze["features"].items())[1:]:
                run_group(conn,model,fold,columns,parts,protocol,options.replay)
                print(f"{model} fold {fold} complete | {conn.execute('SELECT COUNT(*) FROM fits').fetchone()[0]} persisted fits",flush=True)
        conn.close()


if __name__=="__main__":
    main()

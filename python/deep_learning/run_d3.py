"""D3 financial runner. Fit records commit atomically; replay is slot-limited."""
import argparse
import hashlib
import io
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from benchmark_d3 import peak_mib
from lstm import build, fit, tensor
from mlp import configure, ensemble, predict, rank, rmse
from run_d1 import OUT, ROOT
from sequence_data import training_preprocessing
from verify_development import DATA_FILE, TARGET, folds, load_matched_data

PRIVATE = OUT/"private/d3"
DB = PRIVATE/"training.sqlite3"
HERE = Path(__file__).resolve().parent
APPROVED = "10257d5f1cfcbff60b63a08b0beb2fe36fd1c55849d19e9603afb21937d58499"
SLOTS = [(1,42,1),(2,123,5),(3,2026,9),(4,31415,13),(4,27182,16)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    protocol = HERE/"d3_protocol.json"
    assert digest(protocol)==APPROVED
    p=json.loads(protocol.read_text())
    assert digest(DATA_FILE)==p["dataset_sha256"]
    assert sys.version_info[:3]==(3,14,6) and torch.__version__=="2.15.0+cpu"
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()==p["reference_commit"]
    assert not subprocess.check_output(["git","diff","HEAD","--name-only"],cwd=ROOT)
    env={k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED")}
    assert list(env.values())==["2","2","42"]
    inventory=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).splitlines()
    assert inventory==json.loads((OUT/"d0_manifest.json").read_text())["installed"]
    files=[HERE/name for name in ("run_d3.py","sequence_data.py","lstm.py","mlp.py","d3_protocol.json")]
    sig=dict(code={x.name:digest(x) for x in files},dataset=digest(DATA_FILE),maps=digest(PRIVATE/"maps.npz"),
             environment=env,packages=inventory,python=sys.version,parent=p["reference_commit"])
    subprocess.run(["git","check-ignore","-q",str(DB.relative_to(ROOT))],cwd=ROOT,check=True)
    return p,json.dumps(sig,sort_keys=True)


def open_db(signature, create):
    if not create and not DB.exists():
        raise FileNotFoundError(DB)
    db=sqlite3.connect(DB)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS manifest(signature TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS records(key TEXT PRIMARY KEY, sha TEXT, payload BLOB)")
        if not db.execute("SELECT 1 FROM manifest").fetchone() and create:
            db.execute("INSERT INTO manifest VALUES (?)",(signature,))
        assert db.execute("SELECT signature FROM manifest").fetchall()==[(signature,)]
    return db


def key(fold,model,phase,candidate,seed):
    return f"{fold}/{model}/{phase}/{candidate}/{seed}"


def load(db,k):
    row=db.execute("SELECT sha,payload FROM records WHERE key=?",(k,)).fetchone()
    if row is None:
        return None
    sha,raw=row
    assert hashlib.sha256(raw).hexdigest()==sha,k
    entry=torch.load(io.BytesIO(raw),weights_only=True)
    assert entry["key"]==k
    return entry


def store(db,k,e):
    stream=io.BytesIO()
    torch.save(e,stream)
    raw=stream.getvalue()
    with db:
        db.execute("INSERT INTO records VALUES (?,?,?)",(k,hashlib.sha256(raw).hexdigest(),raw))


def partitions():
    x=pd.read_csv(DATA_FILE,usecols=P["features"])[P["features"]].to_numpy()
    with np.load(PRIVATE/"maps.npz") as maps:
        for f,train,score,inner,val in folds(load_matched_data()):
            def pair(a,b,pa,pb):
                ma=[maps[f"fold{f}_{pa}_{n}"] for n in (5,20)]
                mb=[maps[f"fold{f}_{pb}_{n}"] for n in (5,20)]
                for block,frame in [(ma,a),(mb,b)]:
                    for matrix in block:
                        assert np.array_equal(matrix,frame.session_position.to_numpy()[:,None]+np.arange(1-matrix.shape[1],1))
                y=a[TARGET].to_numpy()
                prep=training_preprocessing(x,ma,y)
                return {n:(x[i],y,prep,x[j],b[TARGET].to_numpy()) for n,i,j in zip((5,20),ma,mb,strict=True)}
            yield f,pair(inner,val,"inner_train","inner_validation"),pair(train,score,"outer_train","outer_score")


def compute(k,part,c,seed,ctrl,epochs):
    x,y,(scaler,scale),vx,vy=part
    start=time.perf_counter()
    kwargs=dict(validation=(vx,vy)) if epochs is None else dict(epochs=epochs)
    model,h,best,steps=fit(x,y,(scaler,scale),c,seed,P,control=ctrl,**kwargs)
    out=predict(model,tensor(scaler,vx),scale)
    return dict(key=k,history=h,best=best,steps=steps,pred=torch.from_numpy(out),weights=model.state_dict(),
                mean=torch.from_numpy(scaler.mean_),scale=torch.from_numpy(scaler.scale_),target_scale=scale,
                seconds=time.perf_counter()-start,peak_MiB=peak_mib())


def verify(e,part,c,ctrl,epochs):
    x,y,(scaler,scale),vx,vy=part
    h=e["history"]
    assert [v[0] for v in h]==list(range(1,len(h)+1))
    assert np.isfinite([v[1] for v in h]).all() and e["steps"]==len(h)*int(np.ceil(len(y)/64))
    if epochs is None:
        assert e["best"]==np.argmin([v[2] for v in h])+1
        assert len(h)==min(P["epochs_max"],e["best"]+P["patience"])
        assert h[e["best"]-1][2]==rmse(vy,e["pred"].numpy())
    else:
        assert len(h)==e["best"]==epochs and all(v[2] is None for v in h)
    assert e["target_scale"]==scale
    np.testing.assert_array_equal(e["mean"],scaler.mean_)
    np.testing.assert_array_equal(e["scale"],scaler.scale_)
    model=build(c,ctrl)
    model.load_state_dict(e["weights"])
    np.testing.assert_array_equal(predict(model,tensor(scaler,vx),scale),e["pred"].numpy())


def process(mode):
    p,signature=settings()
    global P
    P=p
    configure(P)
    replayed=[]
    start=time.perf_counter()
    with (PRIVATE/"training.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        db=open_db(signature,mode=="train")
        for f,inner,outer in partitions():
            if mode=="clean" and f!=1 or mode=="audit" and f==1:
                continue
            def obtain(c,s,ctrl,phase,budget=None,replay=False):
                part=(inner if phase=="inner" else outer)[c["length"]]
                k=key(f,"flat" if ctrl else "lstm",phase,c["id"],s)
                e=load(db,k)
                if e is None:
                    assert mode=="train",k
                    e=compute(k,part,c,s,ctrl,budget)
                    verify(e,part,c,ctrl,budget)
                    store(db,k,e)
                else:
                    verify(e,part,c,ctrl,budget)
                if replay:
                    new=compute(k,part,c,s,ctrl,budget)
                    for name in ("best","steps","history","target_scale"):
                        assert new[name]==e[name],(k,name)
                    for name in ("pred","mean","scale"):
                        assert torch.equal(e[name],new[name]),(k,name)
                    assert all(torch.equal(w,new["weights"][n]) for n,w in e["weights"].items())
                    replayed.append(k)
                return e
            slots=[(s,i) for fold,s,i in SLOTS if fold==f and mode in ("audit","clean")]
            ranks=[]
            for c in P["grid"]:
                entries=[obtain(c,s,False,"inner",replay=(s,c["id"]) in slots) for s in P["seeds"]]
                score=rmse(inner[c["length"]][-1],ensemble([e["pred"].numpy() for e in entries]))
                ranks.append(dict(c,ensemble_rmse=score,epochs=[e["best"] for e in entries]))
            winner=rank(ranks)[0]
            for s,epoch in zip(P["seeds"],winner["epochs"],strict=True):
                replay=any(seed==s for seed,_ in slots)
                if mode=="clean" and replay and winner["id"]!=1:
                    obtain(winner,s,False,"inner",replay=True)
                obtain(winner,s,False,"outer",epoch,replay)
                flat=obtain(winner,s,True,"inner",replay=replay)
                obtain(winner,s,True,"outer",flat["best"],replay)
            print(mode,f,winner["id"],winner["epochs"],flush=True)
        assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0]==380
        db.close()
    result=dict(mode=mode,replayed=replayed,wall_seconds=time.perf_counter()-start,peak_MiB=peak_mib())
    (PRIVATE/f"{mode}_summary.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","verify","audit","clean"])
    process(parser.parse_args().mode)

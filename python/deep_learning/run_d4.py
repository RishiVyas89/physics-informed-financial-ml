"""Transactional matched D4 fits and slot-limited replay; reuse D3 record checks."""
import argparse
import importlib.util
import json
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_d3
import lstm_d4
from mlp import configure,ensemble,rank,rmse
from sequence_data import training_preprocessing
from verify_d4_design import DATA_FILE, TARGET, ROOT, OUT, PRIVATE, GROUPS, folds, load_matched_data, digest, eligible, session_ordinals

HERE=Path(__file__).resolve().parent
DB=PRIVATE/"fits.sqlite3"
APPROVED="fc7a3d7cbd11d2938e065352f61fcb79028ca9f5a38b1fac6a2a612cce4ec28c"


def settings():
    path=HERE/"d4_protocol.json"
    approval=json.loads((OUT/"d4_approval.json").read_text(encoding="utf-8-sig"))
    assert digest(path)==approval["frozen_sha256"]==APPROVED
    p=json.loads(path.read_text())
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==p["parent"]
    assert not subprocess.check_output(["git","diff","HEAD","--name-only"])
    assert digest(DATA_FILE)==p["dataset_sha256"] and p["features"]==GROUPS
    for name,h in p["hashes"].items():
        assert digest(ROOT/name)==h,name
    assert (sys.version_info[:3],torch.__version__)==((3,14,6),"2.15.0+cpu")
    assert [os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED")]==["2","2","42"]
    installed=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).splitlines()
    assert installed==json.loads((OUT/"d0_manifest.json").read_text())["installed"]
    subprocess.run(["git","check-ignore","-q",str(DB.relative_to(ROOT))],check=True)
    src=["run_d4.py","lstm_d4.py","lstm.py","run_d3.py","mlp.py","sequence_data.py","verify_d4_design.py"]
    signature=dict(source={n:digest(HERE/n) for n in src},protocol=APPROVED,packages=installed,python=sys.version,
                   maps=p["hashes"][str((PRIVATE/"maps.npz").relative_to(ROOT).as_posix())])
    return p,json.dumps(signature,sort_keys=True),approval["started_utc"]+8*3600


def engine(p):
    spec=importlib.util.spec_from_file_location("_d4_record_engine",run_d3.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fit,module.build,module.tensor=lstm_d4.fit,lstm_d4.build,lstm_d4.tensor
    module.P=p["shared_d3_policy"]
    module.DB=DB
    return module


def partitions(group):
    raw=pd.read_csv(DATA_FILE,parse_dates=["Date"])
    x=raw[GROUPS[group]].to_numpy()
    sessions=session_ordinals(raw.Date)
    with np.load(PRIVATE/"maps.npz") as maps:
        for f,train,score,inner,val in folds(load_matched_data()):
            def pair(a,b,pa,pb):
                data=[]
                for df,part in ((a,pa),(b,pb)):
                    indices=[maps[f"{f}_{part}_{group}_{n}"] for n in (5,20)]
                    for n,ix in zip((5,20),indices,strict=True):
                        np.testing.assert_array_equal(ix,maps[f"{f}_{part}_L1_{n}"])
                        np.testing.assert_array_equal(sessions[ix],ix[:,-1,None]+np.arange(1-n,1))
                    origins=indices[0][:,-1]
                    np.testing.assert_array_equal(origins,indices[1][:,-1])
                    expected=df.session_position.to_numpy()
                    np.testing.assert_array_equal(origins,expected[19:] if part.endswith("train") else expected)
                    data.append((indices,raw[TARGET].to_numpy()[origins]))
                (ma,y),(mb,vy)=data
                prep=training_preprocessing(x,ma,y)
                unique=x[np.unique(np.concatenate([ix.ravel() for ix in ma]))]
                np.testing.assert_allclose(prep[0].mean_,unique.mean(0),atol=1e-14,rtol=1e-12)
                np.testing.assert_allclose(prep[0].scale_,unique.std(0),atol=1e-14,rtol=1e-12)
                return {n:(x[i],y,prep,x[j],vy) for n,i,j in zip((5,20),ma,mb,strict=True)}
            yield f,pair(inner,val,"inner_train","inner_validation"),pair(train,score,"outer_train","outer_score")


def process(mode):
    p,signature,deadline=settings()
    eng=engine(p)
    policy=eng.P
    configure(policy)
    seeds=policy["seeds"]
    start=time.perf_counter()
    replayed=[]
    with (PRIVATE/"runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        db=eng.open_db(signature,mode=="train")
        baseline={}
        for group,cols in GROUPS.items():
            for f,inner,outer in partitions(group):
                slots=[(s,i) for fold,g,s,i in p["audit_slots"] if fold==f and (group=="L1" or group==g)
                       and ((mode=="clean" and fold==1) or (mode=="audit" and fold!=1))]
                if mode in ("clean","audit") and not slots:
                    continue
                def obtain(c,s,phase,budget=None,replay=False):
                    if time.time()>deadline-120:
                        raise TimeoutError("Budget reserve reached; committed records retained")
                    part=(inner if phase=="inner" else outer)[c["length"]]
                    k=eng.key(f,group,phase,c["id"],s)
                    e=eng.load(db,k)
                    if e is None:
                        if mode!="train": raise KeyError(k)
                        e=eng.compute(k,part,c,s,False,budget)
                        eng.verify(e,part,c,False,budget)
                        eng.store(db,k,e)
                    else:
                        eng.verify(e,part,c,False,budget)
                    if replay and k not in replayed:
                        fresh=eng.compute(k,part,c,s,False,budget)
                        for name in ("history","best","steps","target_scale"):
                            assert fresh[name]==e[name],(k,name)
                        for name in ("pred","mean","scale"):
                            assert torch.equal(fresh[name],e[name]),(k,name)
                        assert all(torch.equal(w,fresh["weights"][n]) for n,w in e["weights"].items())
                        replayed.append(k)
                    return e
                ranks=[]
                for g in p["grid"]:
                    c=lstm_d4.candidate(g,len(cols))
                    entries=[obtain(c,s,"inner",replay=group!="L1" and (s,c["id"]) in slots) for s in seeds]
                    ranks.append(dict(c,ensemble_rmse=rmse(inner[c["length"]][-1],ensemble([e["pred"].numpy() for e in entries])),
                                      epochs={s:e["best"] for s,e in zip(seeds,entries,strict=True)}))
                w=rank(ranks)[0]
                if group=="L1":baseline[f]=w
                control,epochs=lstm_d4.controlled(baseline[f],len(cols),baseline[f]["epochs"],seeds)
                for s in seeds:
                    replay=any(seed==s for seed,_ in slots)
                    if replay:obtain(w,s,"inner",replay=True)
                    obtain(w,s,"tuned",w["epochs"][s],replay)
                    if group!="L1":obtain(control,s,"controlled",epochs[s],replay)
                print(mode,group,f,w["id"],flush=True)
        assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0]==1780
        db.close()
    (PRIVATE/f"{mode}_summary.json").write_text(json.dumps(dict(mode=mode,replayed=replayed,
        wall_seconds=time.perf_counter()-start,peak_MiB=eng.peak_mib()),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","verify","audit","clean"])
    process(parser.parse_args().mode)

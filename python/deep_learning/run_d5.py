"""Single-writer D5 runner. The clean audit reads a closed copy of the original archive."""
import argparse
import hashlib
import json
import msvcrt
import os
import pickle
import random
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_d3 import peak_mib
from mlp import configure, EarlyStop, ensemble, preprocess, rmse
from structured_d5 import BOUND, EPS, FEATURES, Forecaster, baseline, design, fit_baseline, objective
from verify_d5 import DATA_FILE, EXPECTED, OUT, ROOT, TARGET, digest, folds, load_matched_data

HERE = Path(__file__).resolve().parent
PRIVATE = OUT / "private/d5"
DB = PRIVATE / "fits.sqlite3"
P = json.loads((HERE / "d5_protocol.json").read_bytes())
APP = json.loads((OUT / "d5_approval.json").read_bytes())
DEADLINE = APP["start"] + 7200


def signature():
    assert digest(HERE/"d5_protocol.json") == APP["protocol"] == "23e0f709d20558d7736c65ee206fe5f51243360965756840702b5c04ce40af33"
    assert digest(DATA_FILE) == EXPECTED == P["dataset_sha256"]
    for name,h in P["source_hashes"].items():
        assert digest(HERE/name)==h
    packages=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).splitlines()
    assert packages == json.loads((OUT/"d0_manifest.json").read_bytes())["installed"]
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()==P["parent"]
    subprocess.run(["git","diff","--quiet","HEAD"],cwd=ROOT,check=True)
    subprocess.run(["git","check-ignore","-q",str(DB.relative_to(ROOT))],cwd=ROOT,check=True)
    return json.dumps([APP["protocol"],digest(Path(__file__)),digest(HERE/"mlp.py"),packages,sys.version,EXPECTED])


def store(db,key,value):
    raw=pickle.dumps(value,protocol=5)
    with db:
        db.execute("INSERT INTO records VALUES(?,?,?)",(key,hashlib.sha256(raw).hexdigest(),raw))


def load(db,key):
    row=db.execute("SELECT sha,payload FROM records WHERE key=?",(key,)).fetchone()
    if row is None:
        return None
    assert hashlib.sha256(row[1]).hexdigest()==row[0],key
    return pickle.loads(row[1])


def prepare(train,test,record):
    x=train[list(FEATURES)].to_numpy()
    y=train[TARGET].to_numpy()
    xt=test[list(FEATURES)].to_numpy()
    scaler,s=preprocess(x,y)
    if record is None:
        s0,a=fit_baseline(x,y)
        assert s0==s
    else:
        a=record["coefficients"]
    A=design(x,s)
    residual=A@a+EPS**2-(y/s)**2
    grad=A.T@residual
    assert min(a)>=0 and min(grad)>-1e-6 and max(abs(a*grad))<1e-6
    info=dict(coefficients=a,scale=s,mean=scaler.mean_,std=scaler.scale_,kkt=grad,sse=residual@residual)
    for key,part,arr in [('train',train,x),('test',test,xt)]:
        components=design(arr,s)*a*s**2
        components[:,0]+=EPS**2*s**2
        info[key+'_components']=components
        info[key+'_baseline']=baseline(arr,s,a)
        info[key+'_positions']=part.session_position.to_numpy()
        np.testing.assert_allclose(components.sum(axis=1),info[key+'_baseline']**2,rtol=1e-14)
    if record is not None:
        for k,v in info.items(): np.testing.assert_array_equal(v,record[k])
    tensor=lambda z:torch.tensor(z,dtype=torch.float32)
    return info,(tensor(scaler.transform(x)),tensor(y/s),tensor(info['train_baseline']/s),
                 tensor(scaler.transform(xt)),tensor(info['test_baseline']/s),s)


def fit(part,yval,group,strength,seed,budget):
    wall,cpu=time.perf_counter(),time.process_time()
    x,y,b,xt,bt,s=part
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed)
    model=Forecaster(group in ('P3','P4'))
    assert sum(p.numel() for p in model.parameters())==81
    opts={k:v for k,v in P['optimizer'].items() if k not in ('name','decay_bias')}
    optimizer=torch.optim.AdamW(model.parameters(),lr=P['lr'],weight_decay=0,**opts)
    stop=EarlyStop()
    history=[]
    for epoch in range(1,(budget or P['epochs_max'])+1):
        if time.time()>=DEADLINE: raise TimeoutError("Budget reached; completed records retained")
        for idx in torch.randperm(len(x),generator=rng).split(P['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            pred,g=model(x[idx],b[idx])
            loss=objective(model,pred,y[idx],g,strength)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred,g=model(x,b)
            mse=(pred-y).square().mean().item()
            score=rmse(yval,model(xt,bt)[0].double().numpy()*s) if budget is None else None
            assert np.isfinite(mse) and (score is None or np.isfinite(score))
            history.append((mse,score))
            if budget is None:
                stop.update(epoch,score,model)
                if epoch-stop.epoch>=P['patience']:break
    if budget is None:model.load_state_dict(stop.weights)
    with torch.no_grad():
        pred,g=model(xt,bt)
    return dict(state={k:v.numpy().copy() for k,v in model.state_dict().items()},epoch=stop.epoch or epoch,
                history=history,pred=pred.double().numpy()*s,g=g.double().numpy(),
                seconds=time.perf_counter()-wall,cpu=time.process_time()-cpu)


def validate(r,part,val,group,budget):
    h=np.asarray([z[1] for z in r['history']]) if budget is None else None
    if budget is None:
        assert np.argmin(h)+1==r['epoch']
        assert len(h)==200 or len(h)-r['epoch']==20
        np.testing.assert_allclose(rmse(val,r['pred']),min(h),rtol=1e-14)
    else: assert budget==len(r['history'])==r['epoch']
    model=Forecaster(group in ('P3','P4'))
    model.load_state_dict({k:torch.from_numpy(v) for k,v in r['state'].items()})
    with torch.no_grad(): pred,g=model(part[3],part[4])
    np.testing.assert_array_equal(pred.double().numpy()*part[-1],r['pred'])
    np.testing.assert_array_equal(g.double().numpy(),r['g'])
    assert np.isfinite(r['pred']).all() and min(r['pred'])>0 and max(abs(r['g']))<=BOUND+1e-7
    if model.hybrid:
        np.testing.assert_allclose(r['pred'],part[4].double().numpy()*part[-1]*np.exp(r['g']),rtol=2e-7)


def run(mode):
    start,cpu=time.time(),time.process_time()
    sig=signature()
    configure(P)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    lock=(PRIVATE/'runner.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    db=sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS manifest(signature TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS records(key TEXT PRIMARY KEY,sha TEXT,payload BLOB)")
    if not db.execute("SELECT 1 FROM manifest").fetchone():
        assert mode=='train'
        with db:db.execute("INSERT INTO manifest VALUES(?)",(sig,))
    assert db.execute("SELECT signature FROM manifest").fetchall()==[(sig,)]
    ranked=[]; replay=[]
    for f,outer,score,inner,val in folds(load_matched_data()):
        parts={}
        for phase,tr,ev in [('inner',inner,val),('outer',outer,score)]:
            key=f'{f}/base/{phase}'
            previous=load(db,key)
            assert previous is not None or mode=='train'
            info,parts[phase]=prepare(tr,ev,previous)
            if previous is None:store(db,key,info)
        for group,grid in P['strength_grid'].items():
            def obtain(phase,i,seed,budget=None,repeat=False):
                key=f'{f}/{group}/{phase}/{i}/{seed}'
                r=load(db,key)
                labels=val[TARGET].to_numpy() if phase=='inner' else None
                if r is None or repeat:
                    assert repeat or mode=='train'
                    fresh=fit(parts[phase],labels,group,grid[i-1],seed,budget)
                    if repeat:
                        for k in ['epoch','history','pred','g']:np.testing.assert_array_equal(fresh[k],r[k])
                        for k,v in fresh['state'].items():np.testing.assert_array_equal(v,r['state'][k])
                        replay.append(key)
                    else:
                        store(db,key,fresh)
                        r=fresh
                validate(r,parts[phase],labels,group,budget)
                return r
            candidates=[]
            for i,lam in enumerate(grid,1):
                rows=[obtain('inner',i,seed) for seed in P['seeds']]
                candidates.append(dict(fold=f,group=group,id=i,strength=lam,
                    rmse=rmse(val[TARGET],ensemble([r['pred'] for r in rows])),epochs=[r['epoch'] for r in rows]))
            order=sorted(candidates,key=lambda r:(r['rmse'],r['id']))
            for j,r in enumerate(order,1):ranked.append(dict(**r,rank=j))
            best=order[0]
            for seed,budget in zip(P['seeds'],best['epochs'],strict=True):obtain('outer',best['id'],seed,budget)
            slots=P['audit']['slots'][:1] if mode=='clean' else P['audit']['slots'][1:] if mode=='audit' else []
            for fold,g,seed in slots:
                if (f,group)!=(fold,g):continue
                obtain('inner',best['id'],seed,repeat=True)
                obtain('outer',best['id'],seed,best['epochs'][P['seeds'].index(seed)],True)
                if len(grid)>1:
                    far=max(range(1,len(grid)+1),key=lambda i:(abs(i-best['id']),-i))
                    obtain('inner',far,seed,repeat=True)
            print(mode,f,group,flush=True)
    assert db.execute('SELECT COUNT(*) FROM records').fetchone()[0]==248
    db.close()
    import pandas as pd
    if mode=='train':pd.DataFrame(ranked).to_csv(OUT/'d5_rankings.csv',index=False)
    else:np.testing.assert_allclose(pd.read_csv(OUT/'d5_rankings.csv').rmse,[r['rmse'] for r in ranked],rtol=1e-13)
    (PRIVATE/f'{mode}_summary.json').write_text(json.dumps(dict(start=start,end=time.time(),cpu=time.process_time()-cpu,
        peak_MiB=peak_mib(),refits=replay,rankings=len(ranked)),indent=2))
    lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','audit','clean'])
    run(parser.parse_args().mode)

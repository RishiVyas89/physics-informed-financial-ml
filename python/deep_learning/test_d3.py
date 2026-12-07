"""Synthetic D3 adversarial checks, including fresh-interpreter deterministic replay."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from lstm import CONTROL_WIDTH, build, fit, tensor
from mlp import configure, ensemble, predict, rank, rmse
from run_d1 import load_protocol
from sequence_data import session_ordinals, training_preprocessing, windows
from evaluate_d1 import metrics
from validate_xgboost_physics import block_means, dm_test, holm


def chronology():
    dates = pd.bdate_range("2022-03-04",periods=47).difference(pd.to_datetime(["2022-04-15"]))
    pos = session_ordinals(dates)
    assert np.array_equal(pos,np.arange(46))
    x = np.arange(46*8,dtype=float).reshape(-1,8)
    origins = np.array([19,22,24])
    m5,r5 = windows(x,pos,origins,5)
    m20,r20 = windows(x,pos,origins,20)
    assert (r5=="eligible").all() and (r20=="eligible").all()
    np.testing.assert_array_equal(x[m5[0]],x[15:20])
    assert (m20[:,-1]==origins).all()
    assert windows(x,pos,[1],5)[1][0]=="history"
    gap = session_ordinals(dates.delete(17))
    assert windows(np.delete(x,17,axis=0),gap,[19],5)[1][0]=="session_gap"
    for bad in (np.nan,np.inf):
        corrupted = x.copy()
        corrupted[17,2] = bad
        assert windows(corrupted,pos,[19],5)[1][0]=="nonfinite"
    y = np.arange(1.,47.)
    maps = [m5,m20]
    prep = training_preprocessing(x,maps,y[origins])
    np.testing.assert_array_equal(prep[0].mean_,x[:25].mean(axis=0))
    np.testing.assert_array_equal(prep[0].var_,x[:25].var(axis=0))
    assert prep[1]==y[origins].mean()
    # Five intervening rows may enter validation windows as predictors only.
    vx,_ = windows(x,pos,[30],20)
    assert origins[-1]+5 < vx[0,-1] and set(range(25,30)).issubset(vx[0])
    y[np.setdiff1d(pos,origins)] = 1e6
    x[25:] += 1e6
    other = training_preprocessing(x,maps,y[origins])
    np.testing.assert_array_equal(prep[0].mean_,other[0].mean_)
    assert prep[1]==other[1]
    for (length,h),width in CONTROL_WIDTH.items():
        c=dict(length=length,hidden=h)
        recurrent = build(c)
        assert sum(p.numel() for p in recurrent.parameters())==4*h*(8+h+2)+h+1
        control = build(c,True)
        assert sum(p.numel() for p in control.parameters())==(8*length+2)*width+1
        single = torch.arange(length*8).reshape(1,length,8)
        assert torch.equal(control[0](single), torch.arange(length*8)[None,:])


def training():
    p = load_protocol()
    configure(p)
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(745,8))
    orig = np.arange(4,745)
    indices,_ = windows(rows,np.arange(len(rows)),orig,5)
    x = rows[indices]
    y = 1+.15*x[:,-1,0]+.12*x[:,-2,0]
    n = 639
    prep = training_preprocessing(rows,[indices[:n]],y[:n])
    c = dict(length=5,hidden=8,lr=.001,weight_decay=.0001)
    fingerprint = hashlib.sha256()
    for control in (False,True):
        def train(seed, **kw):
            return fit(x[:n],y[:n],prep,c,seed,dict(p,epochs_max=200),control=control,**kw)
        net,h,best,steps = train(42,validation=(x[n:],y[n:]))
        v = tensor(prep[0],x[n:])
        out = predict(net,v,prep[1])
        assert best==int(np.argmin([row[2] for row in h]))+1
        assert rmse(y[n:],out)==h[best-1][2] and steps==len(h)*10
        assert rmse(y[n:],out)<rmse(y[n:],np.full(len(out),prep[1]))
        np.testing.assert_allclose(out[0],predict(net,v[:1],prep[1])[0],atol=1e-6)
        modified = rows.copy()
        modified[orig[n]+1:] += 100
        np.testing.assert_array_equal(predict(net,v[:1],prep[1]),predict(net,tensor(prep[0],modified[indices[n:n+1]]),prep[1]))
        for seed,budget in [(42,best),(123,2)]:
            fresh,_,epoch,_ = train(seed,epochs=budget)
            assert epoch==budget
            if seed==42:
                np.testing.assert_array_equal(out,predict(fresh,v,prep[1]))
        buf = io.BytesIO()
        torch.save(dict(state=net.state_dict(),mean=prep[0].mean_.tolist(),scale=prep[0].scale_.tolist(),target=prep[1]),buf)
        buf.seek(0)
        saved=torch.load(buf,weights_only=True)
        scaler=StandardScaler()
        scaler.mean_,scaler.scale_=np.array(saved["mean"]),np.array(saved["scale"])
        restored=build(c,control)
        restored.load_state_dict(saved["state"])
        np.testing.assert_array_equal(out,predict(restored,tensor(scaler,x[n:]),saved["target"]))
        fingerprint.update(out.tobytes())
        fingerprint.update(np.array(h).tobytes())
    _,hist,best,_=fit(x[:n],y[:n],prep,dict(c,lr=0.),42,dict(p,patience=2),validation=(x[n:],y[n:]))
    assert best==1 and len(hist)==3
    assert ensemble([out,out+2]).dtype==np.float64
    np.testing.assert_allclose(ensemble([out,out+2]),out+1)
    candidates=[dict(id=i,parameters=w,ensemble_rmse=s) for i,w,s in [(2,8,1),(1,8,1),(3,9,1),(4,9,.9)]]
    assert [r["id"] for r in rank(candidates)]==[4,1,2,3]
    positions=np.arange(len(out));positions[30:]+=2
    reference=y[n:]+rng.normal(0,.1,len(out))
    d=(out-y[n:])**2-(reference-y[n:])**2
    assert metrics(y[n:],out)["rmse"]==rmse(y[n:],out)
    assert np.isfinite(dm_test(d,4,positions)).all()
    assert np.allclose(holm(np.array([.01,.5])),[.02,.5])
    assert block_means(d[:,None],positions>40,5,positions).shape==(5000,1)
    return fingerprint.hexdigest()


if __name__=="__main__":
    if "--child" in sys.argv:
        print(training())
    else:
        chronology()
        cmd=[sys.executable,str(Path(__file__).resolve()),"--child"]
        runs=[subprocess.check_output(cmd,text=True).strip() for _ in range(2)]
        assert runs[0]==runs[1]
        print("D3 synthetic suite passed; fresh-process digest",runs[0])

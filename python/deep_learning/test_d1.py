"""Adversarial D1 regression checks on synthetic observations only."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from run_d1 import inner_search, load_protocol, outer_refit, folds
from mlp import EarlyStop, build, configure, ensemble, fit, predict, preprocess, rank, tensor
from metrics import qlike_series
from validate_xgboost_physics import block_means, dm_test
from walk_forward_xgboost import forecast_scores


def fixture():
    protocol = load_protocol()
    configure(protocol)
    protocol.update(epochs_max=4,patience=2)
    rng = np.random.default_rng(42)
    x,v,score = [rng.normal(size=(n,8)) for n in (65,21,20)]
    y,vy,sy = [np.abs(a[:,0])+.1 for a in (x,v,score)]
    prep = preprocess(x,y)
    np.testing.assert_allclose(prep[0].mean_,x.mean(axis=0))
    np.testing.assert_allclose(prep[0].var_,x.var(axis=0))
    assert prep[1]==y.mean()
    outer_x = np.concatenate([x, v])
    outer_y = np.concatenate([y, vy])
    candidates = protocol["grid"][:2]
    def run(v,vy,score,sy):
        results=list(inner_search(x,y,v,vy,protocol,candidates))
        winner=rank([r[0] for r in results])[0]
        selected=next(r for r in results if r[0]==winner)
        outer_prep=preprocess(outer_x,outer_y)
        np.testing.assert_array_equal(outer_prep[0].mean_,outer_x.mean(axis=0))
        np.testing.assert_array_equal(outer_prep[0].var_,outer_x.var(axis=0))
        assert outer_prep[1]==outer_y.mean()
        models=list(outer_refit(outer_x,outer_y,outer_prep,winner,selected[1],protocol))
        digest=hashlib.sha256()
        predictions=[]
        for (seed,model,history,stats), trial in zip(models,selected[1],strict=True):
            assert len(history)==stats["stop_epoch"]==trial["best_epoch"]
            assert stats["steps"]==2*len(history)
            torch.manual_seed(seed)
            initial=build(8,winner)
            assert any(not torch.equal(a,b) for a,b in zip(model.parameters(),initial.parameters()))
            for p in model.parameters():
                digest.update(p.detach().numpy().tobytes())
            predictions.append(predict(model,tensor(outer_prep[0],score),outer_prep[1]))
        mean=ensemble(predictions)
        np.testing.assert_allclose(mean,sum(predictions)/5,atol=0,rtol=1e-15)
        return winner,[r["best_epoch"] for r in selected[1]],digest.hexdigest(),mean
    a=run(v,vy,score,sy)
    b=run(v,vy,score,sy+1000)
    c=run(v,vy,score+1000,sy+1000)
    assert a[:3]==b[:3]==c[:3]
    np.testing.assert_array_equal(a[3],b[3])
    assert not np.array_equal(a[3],c[3])
    first=[]
    for validation in [(v,vy),(v+1000,vy+1000)]:
        fresh_prep=preprocess(x,y)
        np.testing.assert_array_equal(fresh_prep[0].mean_,prep[0].mean_)
        assert fresh_prep[1]==prep[1]
        model,_,_=fit(x,y,fresh_prep,candidates[0],42,dict(protocol,epochs_max=1),validation=validation)
        first.append([p.detach().numpy().copy() for p in model.parameters()])
    for p,q in zip(*first,strict=True):
        np.testing.assert_array_equal(p,q)
    stop=EarlyStop()
    linear=torch.nn.Linear(1,1)
    for epoch,loss in enumerate([4,2,2,3],1):
        linear.weight.data.fill_(epoch)
        stop.update(epoch,loss,linear)
    assert stop.epoch==2 and stop.weights["weight"].item()==2
    linear.load_state_dict(stop.weights)
    linear.bias.data.zero_()
    np.testing.assert_array_equal(predict(linear,torch.ones(2,1),.25),[.5,.5])
    dropout=torch.nn.Dropout(.1)
    assert not torch.equal(dropout(torch.ones(256)),torch.ones(256))
    assert torch.equal(dropout.eval()(torch.ones(256)),torch.ones(256))
    tied=[dict(id=i,ensemble_rmse=1,parameters=p) for i,p in [(9,833),(2,161),(1,161)]]
    assert [r["id"] for r in rank(tied)]==[1,2,9]
    y=np.array([.01,.02,.03,.04])
    raw=np.array([-.002,0,1e-6,.05])
    ratio=(y/np.maximum(raw,1e-6))**2
    s=forecast_scores(y,raw)
    np.testing.assert_allclose([s["rmse"],s["mae"],s["qlike"]],
        [np.sqrt(np.mean((y-raw)**2)),np.mean(abs(y-raw)),np.mean(ratio-1-np.log(ratio))])
    assert s["qlike_floor_count"]==2
    dated=pd.DataFrame({"Date":pd.bdate_range("2000-01-03",periods=2502),"session_position":np.arange(2502)})
    for _,train,score,inner,val in folds(dated):
        assert train.session_position.iloc[-1]+5<score.session_position.iloc[0]
        assert inner.session_position.iloc[-1]+5<val.session_position.iloc[0]
    positions=np.array([0,1,2,8,9,10])
    loss=np.arange(6,dtype=float)
    centered=loss-loss.mean()
    kernel=np.maximum(1-abs(positions[:,None]-positions)/5,0)
    stat=loss.sum()/np.sqrt(centered@kernel@centered)
    np.testing.assert_allclose(dm_test(loss,4,positions),[stat,2*norm.sf(abs(stat))])
    # Each contiguous run is one full block. Crossing the gap would add variability.
    np.testing.assert_allclose(block_means(loss[:,None],np.zeros(6),3,positions),2.5)
    np.testing.assert_allclose(block_means(loss[:,None],np.repeat([0,1],3),3,np.arange(6)),2.5)
    return a[2],hashlib.sha256(a[3].tobytes()).hexdigest()


if __name__=="__main__":
    if "--child" in sys.argv:
        print(json.dumps(fixture()))
    else:
        runs=[subprocess.check_output([sys.executable,__file__,"--child"],text=True).strip() for _ in range(2)]
        assert runs[0]==runs[1]
        print("Synthetic safeguards passed. Fresh-process weights and predictions",runs[0])

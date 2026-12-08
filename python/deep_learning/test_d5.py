"""Synthetic-only architecture, misspecification, replay and CPU checks."""
import hashlib
import io
import json
import time

import numpy as np
import torch
from benchmark_d3 import peak_mib
from evaluate_d1 import metrics
from validate_xgboost_physics import dm_test, block_means
from mlp import preprocess
from structured_d5 import Forecaster, baseline, fit_baseline, objective, variances


def sample(n):
    r = np.random.default_rng(42).normal(0, .01, n+21)
    w = np.lib.stride_tricks.sliding_window_view(r, 22)
    last = w[:, -1]
    return np.column_stack((last,w[:, -2],w[:, -3],abs(last),
        np.linalg.norm(w[:, -5:],axis=1),np.linalg.norm(w,axis=1),
        w[:, -20:].std(axis=1,ddof=1),w[:, -10:].sum(axis=1)))


def experiment(x, y, n, hybrid, strength, epochs):
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    scaler, scale = preprocess(x[:n], y[:n])
    coefficients = fit_baseline(x[:n], y[:n])[1]
    base = torch.tensor(baseline(x, scale, coefficients)/scale,dtype=torch.float32)
    z = torch.tensor(scaler.transform(x),dtype=torch.float32)
    target = torch.tensor(y[:n]/scale,dtype=torch.float32)
    model = Forecaster(hybrid)
    assert sum(p.numel() for p in model.parameters()) == 81
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0,foreach=False)
    if hybrid:
        torch.testing.assert_close(model(z,base)[0],base,rtol=0,atol=0)
    start, cpu = time.perf_counter(), time.process_time()
    for _ in range(epochs):
        for idx in torch.randperm(n,generator=rng).split(64):
            optimizer.zero_grad()
            pred,g = model(z[idx],base[idx])
            loss = objective(model,pred,target[idx],g,strength)
            if strength == 0:
                assert torch.equal(loss,(pred-target[idx]).square().mean())
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
    elapsed, used = time.perf_counter()-start,time.process_time()-cpu
    with torch.no_grad():
        pred,g = model(z,base)
        archive = io.BytesIO()
        torch.save(model.state_dict(),archive)
        archive.seek(0)
        clone = Forecaster(hybrid)
        clone.load_state_dict(torch.load(archive,weights_only=True))
        assert torch.equal(clone(z,base)[0],pred)
        assert (pred>0).all() and torch.isfinite(model(z*1e12,base)[0]).all()
    forecasts = pred.numpy()[n:].astype(float)*scale
    return dict(rmse=float(np.mean((forecasts-y[n:])**2)**.5),mean_abs_g=g[n:].abs().mean().item(),
                mean_g2=g[n:].square().mean().item(),seconds=elapsed,cpu_seconds=used,
                digest=hashlib.sha256(forecasts.tobytes()).hexdigest()), forecasts


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    x = sample(1484)
    np.testing.assert_array_equal(sample(40),x[:40])
    toy = np.ones((1,8)); toy[:,4:6] = [np.sqrt(5),np.sqrt(22)]
    np.testing.assert_allclose(variances(toy),1)
    np.testing.assert_allclose(baseline(toy,1,np.array([0,1,1,1])),np.sqrt(15))
    v = variances(x)
    aligned = np.sqrt(5*(1e-5+v@np.array([.2,.35,.45])))
    adverse = aligned*np.exp(.6*np.tanh(x[:,7]/.02))
    s,coef = fit_baseline(x[:1232],aligned[:1232])
    assert min(coef)>=0
    np.testing.assert_allclose(baseline(x,s,coef),aligned,rtol=1e-10)
    runs = {}
    for name, y, hybrid, lam in [('aligned',aligned,True,.1),('free',adverse,True,0),
            ('weak',adverse,True,.001),('medium',adverse,True,.01),('guided',adverse,True,.1),
            ('strong',adverse,True,100),('positive',adverse,False,0),('generic',adverse,False,.1)]:
        runs[name],forecast = experiment(x,y,1232,hybrid,lam,20)
    assert runs['strong']['mean_abs_g'] < runs['free']['mean_abs_g']
    assert runs['strong']['rmse'] > runs['free']['rmse']
    changed = adverse.copy(); changed[1232:] *= 3
    replay,_ = experiment(x,changed,1232,True,0,20)
    assert replay['digest']==runs['free']['digest']
    changed_x=x.copy();changed_x[1232:]*=3
    np.testing.assert_array_equal(fit_baseline(changed_x[:1232],changed[:1232])[1],fit_baseline(x[:1232],adverse[:1232])[1])
    ensemble=np.mean(np.stack([forecast]*5),axis=0)
    np.testing.assert_allclose(ensemble,forecast)
    metrics(adverse[1232:],ensemble)
    loss=(ensemble-adverse[1232:])**2
    positions=np.arange(len(loss)); positions[126:]+=5
    assert np.isfinite(dm_test(loss,4,positions)).all()
    assert np.isfinite(block_means(loss[:,None],positions>128,5,positions)).all()
    print(json.dumps(dict(training_rows=1232,held_out=252,epochs=20,batch=64,
                          peak_MiB=peak_mib(),runs=runs),indent=2))


if __name__ == "__main__":
    main()

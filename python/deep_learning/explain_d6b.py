"""Read frozen fitted states, verify forecasts, and checkpoint explanation-only calculations."""
import ast
import csv
import hashlib
import io
import json
import pickle
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

import mlp
import lstm
import lstm_d4
from benchmark_d3 import peak_mib
from d6b_gradients import checked, hybrid_base, integrate, synthetic
from structured_d5 import Forecaster
from verify_development import DATA_FILE, EXPECTED, TARGET, folds, load_matched_data

C=Path(__file__).resolve().parent
ROOT=C.parents[1]
T=ROOT/'results/tables'
D=T/'deep_learning'
OUT=T/'attribution'
PRIVATE=D/'private/d6b'
J=lambda p:json.loads(p.read_bytes())
P=J(C/'d6b_protocol.json')
SEEDS=P['seeds']
read=lambda p:pd.read_csv(p,float_precision='round_trip')
h=lambda b:hashlib.sha256(b).hexdigest()


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def integrity():
    assert digest(C/'d6b_protocol.json')==(OUT/'protocol.sha256').read_text().split()[0]
    assert digest(DATA_FILE)==P['dataset_sha256']==EXPECTED
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==P['parent']
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    subprocess.run(['git','check-ignore','-q',PRIVATE.relative_to(ROOT).as_posix()+'/state'],cwd=ROOT,check=True)
    m=D/'private/d5/reviewed_integration_inventory.csv'
    assert digest(m)=='9ac3efeeea2bc9687ed3b7c4010243681b9b9c92cbeee0fcc54bd9ab4824efce'
    for r in csv.DictReader(m.open()):assert digest(ROOT/r['path'])==r['sha256']
    a=J(T/'consolidated/d6a_reproducibility.json')
    assert digest(C/'consolidate_d6.py')==a['generator_sha256']
    for name,sha in a['aggregate_sha256'].items():assert digest(ROOT/'results'/name)==sha
    for k,v in J(C/'d4_protocol.json')['hashes'].items():assert digest(ROOT/k)==v
    for k,v in J(D/'d3_reproducibility.json')['private_reference_sha256'].items():assert digest(ROOT/k)==v
    assert digest(D/'private/d3/maps.npz')==J(D/'d3_reproducibility.json')['signature']['maps']
    assert digest(D/'private/d5/fits.sqlite3')=='eaa5894b18d5ab44dd0950ea6fd2651a41a68f2e676884ae210b387bf5020cbf'
    for folder,name,field in [('.venv','original_environment','pip_freeze'),('.venv-dl','d0_manifest','installed')]:
        record=J(D/(name+'.json'))
        assert subprocess.check_output([str(ROOT/folder/'Scripts/python.exe'),'-m','pip','freeze','--all'],text=True).splitlines()==record[field]
        for k,v in record.get('sha256',{}).items():assert digest(ROOT/k)==v


def record(i,key):
    dbfile=D/f'private/d{i}'/('training.sqlite3' if i==3 else 'fits.sqlite3')
    with sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        if i==2:
            raw=db.execute('select payload from fits where (phase,model,fold,candidate,seed)=(?,?,?,?,?)',key).fetchone()[0]
        else:
            sha,raw=db.execute('select sha,payload from records where key=?',(key,)).fetchone()
            assert sha==h(raw)
    return (pickle.loads(raw) if i==5 else torch.load(io.BytesIO(raw),weights_only=True)),h(raw)


def category(name):
    if name.startswith('hurst'):return 'Hurst'
    if name.startswith('pe_'):return 'entropy'
    if name.startswith('diff_'):return 'diffusion'
    return 'conventional'


def aligned(z,score):
    z=z.sort_values('Date').reset_index(drop=True)
    np.testing.assert_array_equal(pd.to_datetime(z.Date),score.Date)
    np.testing.assert_allclose(z.actual,score[TARGET],atol=5e-16,rtol=0)
    if 'session_position' in z:np.testing.assert_array_equal(z.session_position,score.session_position)
    return z


def tree_unit(label,f,score):
    folder=T/'xgboost/physics';m=label.split('/')[1];cols=P['features'][label]
    assert cols==J(folder/'features.json')[m]
    model=xgb.Booster(params={'nthread':2});path=folder/f'{m}_fold{f}.ubj';model.load_model(path)
    assert model.feature_names==cols
    z=aligned(read(folder/'predictions.csv').query('model==@m and fold==@f'),score)
    assert np.isfinite(score[cols]).all().all()
    data=xgb.DMatrix(score[cols],nthread=2)
    pred=model.predict(data);np.testing.assert_allclose(pred,z.prediction,atol=2e-7,rtol=2e-5)
    vals=model.predict(data,pred_contribs=True).astype(float)
    err=np.abs(vals.sum(axis=1)-pred)
    np.testing.assert_allclose(vals.sum(axis=1),pred,atol=2e-6,rtol=1e-5)
    return dict(attrs={('tree','forecast','native'):vals[:,:-1]},checks=[dict(max_error=err.max(),bias=vals[:,-1].mean(),
        reload_error=max(abs(pred-z.prediction)))],hashes=[digest(path)],positions=score.session_position.to_numpy())


def load_unit(label,f,tr,sc,raw):
    phase,name=label.split('/');i=int(phase[1:]);cols=P['features'][label];hy=i==5 and name in ('P3','P4')
    prefix='d'+str(i)
    if i==1:cfg=J(D/'d1_selected_parameters.json')[str(f)]['winner']
    elif i==5 and name!='P2':cfg=read(D/'d5_rankings.csv').query('fold==@f and group==@name and rank==1').iloc[0].to_dict()
    elif i in (2,3,4):
        select=read(D/f'{prefix}_selected.csv')
        select=select[select.fold==f]
        if 'phase' in select:select=select[select.phase=='tuned']
        cfg=select[select.get('model',select.get('group'))==name].iloc[0].to_dict()
    if i==1:arc=read(D/f'private/d1/fold{f}_forecasts.csv')
    else:
        arc=read(D/f'private/{prefix}/forecasts.csv').query('fold==@f')
        if i==2:arc=arc.query("model==@name and phase=='tuned'")
        if i==4:arc=arc.query("group==@name and phase=='tuned'")
        if i==5:arc=arc.query('group==@name')
    archive=aligned(arc,sc)
    hashes=[];struct={}
    xt=tr[cols].to_numpy();xs=sc[cols].to_numpy()
    trainpos=tr.session_position.to_numpy(); pos=sc.session_position.to_numpy()
    scale_rows=xt
    if i in (3,4):
        with np.load(D/f'private/{prefix}/maps.npz') as maps:
            def ix(part,n):
                return maps[f'fold{f}_{part}_{n}' if i==3 else f'{f}_{part}_{name}_{n}']
            n=int(cfg['length'])
            mt,ms=ix('outer_train',n),ix('outer_score',n)
            trainpos=trainpos[19:] if i==4 else trainpos
            np.testing.assert_array_equal(mt,trainpos[:,None]+np.arange(1-n,1))
            np.testing.assert_array_equal(ms,pos[:,None]+np.arange(1-n,1))
            rawx=raw[cols].to_numpy();xt=rawx[mt];xs=rawx[ms]
            scale_rows=rawx[np.unique(np.concatenate([ix('outer_train',w).ravel() for w in (5,20)]))]
    if i==5:
        base,bs=record(i,f'{f}/base/outer');hashes.append(bs)
        s=base['scale'];a=base['coefficients']
        allx=sc[P['features']['D5/P4']].to_numpy()
        comp=np.column_stack((np.full(len(sc),(1e-16+a[0])*s*s),5*a[1]*allx[:,0]**2,a[2]*allx[:,4]**2,5/22*a[3]*allx[:,5]**2))
        np.testing.assert_allclose(comp,base['test_components'],rtol=1e-12,atol=1e-18)
        B=np.sqrt(comp.sum(1));np.testing.assert_allclose(B,base['test_baseline'],rtol=1e-12)
        struct.update(components=comp,baseline=B)
        if name=='P2':
            np.testing.assert_allclose(B,archive.ensemble,rtol=1e-12)
            return dict(struct=struct,hashes=hashes,positions=pos)
    models=[];targets=[]
    for seed in SEEDS:
        if i==1:
            path=ROOT/f'results/models/deep_learning/d1/fold{f}_seed{seed}.pt'
            e=torch.load(path,weights_only=True);hs=digest(path)
            assert e['features']==cols and e['seed']==seed and e['candidate']==cfg['id']
            net=mlp.build(len(cols),cfg);net.load_state_dict(e['state'])
        elif i==2:
            e,hs=record(i,('tuned',name,f,int(cfg['id']),seed))
            net=mlp.build(len(cols),dict(cfg,hidden=ast.literal_eval(cfg['hidden'])));net.load_state_dict(e['weights'])
        elif i in (3,4):
            key=f"{f}/lstm/outer/{cfg['id']}/{seed}" if i==3 else f"{f}/{name}/tuned/{cfg['id']}/{seed}"
            e,hs=record(i,key);net=lstm.Recurrent(cfg['hidden']) if i==3 else lstm_d4.Recurrent(len(cols),cfg['hidden'])
            net.load_state_dict(e['weights'])
        else:
            e,hs=record(i,f"{f}/{name}/outer/{int(cfg['id'])}/{seed}");net=Forecaster(hy)
            net.load_state_dict({k:torch.from_numpy(v) for k,v in e['state'].items()})
        hashes.append(hs);net.eval()
        mean,std,s=(base['mean'],base['std'],base['scale']) if i==5 else (np.asarray(e['mean']),np.asarray(e['scale']),e['target_scale'])
        np.testing.assert_allclose(mean,scale_rows.mean(0),atol=1e-13)
        np.testing.assert_allclose(std,scale_rows.std(0),atol=1e-13)
        model_fn=functions(net,mean,std,s,base['coefficients'] if hy else None,i==5)
        models.append(model_fn)
        targets.append(archive[f'LSTM_{seed}' if i==3 else str(seed)].to_numpy())
    z=torch.tensor((xs-mean)/std,dtype=torch.float32)
    ids=np.array([(len(xt)-1)//3,2*(len(xt)-1)//3])
    refs=torch.tensor((xt[ids]-mean)/std,dtype=torch.float32)
    pick=np.arange(0,252,21);attr={};checks=[];perm=[];neural=[]
    for seed,func,target in zip(SEEDS,models,targets):
        with torch.no_grad():pred=func['forecast'](z).numpy()
        np.testing.assert_allclose(pred,target,atol=2e-7,rtol=2e-5)
        neural.append(pred)
        if hy:
            with torch.no_grad():
                g=func['log_correction'](z).numpy();raw_f=func['raw'](z).numpy()
            np.testing.assert_allclose(g,np.log(2)*np.tanh(raw_f),atol=1e-7)
            np.testing.assert_allclose(pred,B*np.exp(g),rtol=4e-7)
            assert np.max(abs(g))<=np.log(2)+1e-7
            struct[seed]=(raw_f,g)
        for unit,fn in func.items():
            if unit=='raw':continue
            secondary=[]
            for j,ref in enumerate([torch.zeros_like(refs[0]),*refs]):
                reference=ref.expand_as(z[pick]);absolute=.001 if unit=='log_correction' else 2e-5
                a,check=checked(fn,z[pick],reference,absolute)
                checks.append(dict(seed=seed,unit=unit,reference=['mean','train1','train2'][j],
                    reload_error=np.max(abs(pred-target)),**check))
                if j==0:attr[seed,unit,'mean']=a
                else:secondary.append(a)
            attr[seed,unit,'training pair']=np.mean(secondary,axis=0)
    for unit in [u for u in models[0] if u!='raw']:
        q=z[:1];ref=torch.zeros_like(q)
        def ens(v):return torch.stack([m[unit](v) for m in models]).mean(0)
        direct=integrate(ens,q,ref,32)
        sep=torch.stack([integrate(m[unit],q,ref,32) for m in models]).mean(0)
        torch.testing.assert_close(direct,sep,atol=3e-7,rtol=1e-5)
        assert torch.equal(direct,integrate(ens,q,ref,32))
    ens=np.mean(neural,axis=0);orig=loss(sc[TARGET].to_numpy(),ens)
    indices=np.arange(len(sc))
    for run in np.split(indices,np.flatnonzero(np.diff(pos)!=1)+1):
        count=(len(run)//5)*5
        if count:indices[run[:count]]=np.roll(run[:count],5)
    for group in sorted(set(map(category,cols))):
        mask=[k for k,c in enumerate(cols) if category(c)==group]
        zp=z.clone();zp[...,mask]=z[indices][...,mask]
        with torch.no_grad():out=np.mean([m['forecast'](zp).numpy() for m in models],axis=0)
        diff=loss(sc[TARGET].to_numpy(),out)-orig
        perm.append(dict(group=group,delta_rmse=diff[0],delta_mae=diff[1],delta_qlike=diff[2]))
    return dict(attrs=attr,checks=checks,hashes=hashes,struct=struct,perm=perm,positions=pos[pick],
                training_reference_positions=trainpos[ids],donors=pos[indices])


def functions(net,mean,std,s,coef,positive):
    if not positive:return {'forecast':lambda z:net(z).flatten().double()*s}
    if coef is None:return {'forecast':lambda z:net(z)[0].double()*s}
    mu,sd,a=map(torch.as_tensor,(mean,std,coef))
    def raw(z):return net.output(torch.relu(net.hidden(z))).flatten()
    def correction(z):return np.log(2)*torch.tanh(raw(z))
    def forecast(z):return hybrid_base(z,mu,sd,s,a)*correction(z).exp().double()
    return dict(forecast=forecast,log_correction=correction,raw=raw)


def loss(y,p):
    ratio=(y/np.maximum(p,1e-6))**2
    return np.array([np.mean((y-p)**2)**.5,np.mean(abs(y-p)),np.mean(ratio-np.log(ratio)-1)])


def main():
    start=time.time();cpu=time.process_time()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    integrity()
    bench=synthetic()
    (OUT/'synthetic.json').write_text(json.dumps(bench,indent=2))
    PRIVATE.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(DATA_FILE);data=load_matched_data()
    signature=h((digest(C/'d6b_protocol.json')+digest(Path(__file__))+digest(C/'d6b_gradients.py')).encode())
    for label in P['features']:
        for f,tr,sc,inner,val in folds(data):
            assert val.session_position.iloc[0]-inner.session_position.iloc[-1]==sc.session_position.iloc[0]-tr.session_position.iloc[-1]==6
            if time.time()>P['started']+P['seconds']-60:raise TimeoutError('Reached recoverable checkpoint')
            file=PRIVATE/(label.replace('/','_')+f'_fold{f}.pkl')
            if file.exists():
                assert digest(file)==file.with_suffix('.sha256').read_text()
                assert pickle.loads(file.read_bytes())['signature']==signature
                continue
            wall=time.perf_counter();clock=time.process_time()
            obj=tree_unit(label,f,sc) if label.startswith('XGB/') else load_unit(label,f,tr,sc,raw)
            obj.update(signature=signature,label=label,fold=f,seconds=time.perf_counter()-wall,cpu=time.process_time()-clock,
                       peak_MiB=peak_mib())
            tmp=file.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(obj,protocol=5))
            file.with_suffix('.sha256').write_text(digest(tmp));tmp.replace(file)
        print(label,'verified',flush=True)
    (OUT/'runner.json').write_text(json.dumps(dict(start=start,end=time.time(),cpu=time.process_time()-cpu,peak_MiB=peak_mib()),indent=2))


if __name__=='__main__':main()

"""Read the completed, local archive and publish aggregate development diagnostics."""
import ast
import json
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from evaluate_d1 import METRICS,metrics,read
from metrics import qlike_series
from run_d5 import DB,PRIVATE,P,OUT,ROOT,FEATURES,EPS,BOUND,load,folds,load_matched_data,TARGET
from validate_xgboost_physics import dm_test,holm,block_means,BLOCK_LENGTHS,BOOTSTRAP_REPS,SEED,HAC_LAGS
from verify_d4_design import references
from walk_forward_xgboost import load_ridge_reference


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f"d5_{name}.csv",index=False)


def collect():
    ranks=pd.read_csv(OUT/'d5_rankings.csv')
    frames=[]; coefficients=[]; shares=[]; corrections=[]; trials=[]
    seeds=list(map(str,P['seeds']))
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for f,train,score,inner,val in folds(load_matched_data()):
            for phase,tr,ev in [('inner',inner,val),('outer',train,score)]:
                base=load(db,f'{f}/base/{phase}')
                s=base['scale']; a=base['coefficients']
                x=tr[list(FEATURES)].to_numpy()
                np.testing.assert_allclose(x.mean(axis=0),base['mean'],rtol=1e-13,atol=1e-15)
                np.testing.assert_allclose(x.std(axis=0),base['std'],rtol=1e-13)
                assert s==np.mean(tr[TARGET].to_numpy())
                A=np.column_stack([np.ones(len(tr)),5*(tr.r/s)**2,(tr.RV5_past/s)**2,5/22*(tr.RV22_past/s)**2])
                target=(tr[TARGET].to_numpy()/s)**2-EPS**2
                # Independent active-face least squares and complementary slackness.
                active=a>0
                alt=np.zeros(4);alt[active]=np.linalg.lstsq(A[:,active],target,rcond=None)[0]
                np.testing.assert_allclose(alt,a,atol=1e-10)
                grad=A.T@(A@a-target)
                assert min(grad)>-1e-6 and max(abs(a*grad))<1e-6
                coefficients.append(dict(fold=f,partition=phase,scale=s,intercept_daily=(EPS**2+a[0])*s**2/5,
                    daily_weight=a[1],weekly_weight=a[2],monthly_weight=a[3],scaled_variance_sse=base['sse'],
                    max_complementarity=max(abs(a*grad))))
            block=score[['Date','session_position',TARGET]].rename(columns={TARGET:'actual'}).reset_index(drop=True)
            block['fold']=f
            lo,hi=train.RV22_past.quantile([1/3,2/3])
            block['regime']=np.select([score.RV22_past<=lo,score.RV22_past<=hi],['low','medium'],default='high')
            block['extreme']=block.actual>=train[TARGET].quantile(.95)
            archived=read(OUT/f'private/d1/fold{f}_forecasts.csv')
            archived['Date']=pd.to_datetime(archived.Date)
            for col in ['Date','session_position','actual','fold']:np.testing.assert_array_equal(archived[col],block[col])
            frames.append(block.assign(group='P0',**{k:archived[k].to_numpy() for k in seeds+['ensemble']}))
            frames.append(block.assign(group='P2',ensemble=base['test_baseline']))
            for name,mask in masks(block):
                comp=base['test_components'][mask,:]
                for i,k in enumerate(['intercept','daily','weekly','monthly']):
                    shares.append(dict(fold=f,regime=name,component=k,n=len(comp),mean_variance=comp[:,i].mean() if len(comp) else np.nan,
                                       mean_origin_share=(comp[:,i]/comp.sum(axis=1)).mean() if len(comp) else np.nan))
            for group,grid in P['strength_grid'].items():
                selection=ranks.query('fold==@f and group==@group')
                order=[]; win=selection.loc[selection['rank']==1].iloc[0]
                records=[]
                for i,lam in enumerate(grid,1):
                    inn=[]
                    for seed in P['seeds']:
                        rec=load(db,f'{f}/{group}/inner/{i}/{seed}')
                        inn.append(rec);h=rec['history'];best=rec['epoch']-1
                        trials.append(dict(fold=f,group=group,grid=i,seed=seed,phase='inner',best_epoch=best+1,
                            stop_epoch=len(h),best_validation=h[best][1],last_validation=h[-1][1],
                            late_overfit=h[-1][0]<h[best][0] and h[-1][1]>h[best][1],seconds=rec['seconds'],cpu=rec['cpu']))
                    estimate=np.stack([r['pred'] for r in inn]).mean(axis=0)
                    error=np.linalg.norm(estimate-val[TARGET].to_numpy())/np.sqrt(len(val))
                    row=selection[selection.id==i].iloc[0]
                    np.testing.assert_allclose(error,row.rmse,rtol=1e-13)
                    assert ast.literal_eval(row.epochs)==[r['epoch'] for r in inn]
                    order.append((error,i))
                assert [i for _,i in sorted(order)]==selection.sort_values('rank').id.tolist()
                for seed,epoch in zip(P['seeds'],ast.literal_eval(win.epochs),strict=True):
                    rec=load(db,f'{f}/{group}/outer/{win.id}/{seed}')
                    assert epoch==len(rec['history'])
                    records.append(rec)
                    trials.append(dict(fold=f,group=group,grid=win.id,seed=seed,phase='outer',best_epoch=epoch,
                        stop_epoch=epoch,seconds=rec['seconds'],cpu=rec['cpu']))
                arr=np.stack([r['pred'] for r in records])
                frames.append(block.assign(group=group,ensemble=arr.mean(axis=0),**dict(zip(seeds,arr,strict=True))))
                if group in ('P3','P4'):
                    gs=np.stack([r['g'] for r in records])
                    for name,mask in masks(block):
                        if not mask.any():
                            corrections.append(dict(group=group,fold=f,regime=name,n_seed_origins=0))
                            continue
                        g=gs[:,mask];mult=np.exp(g)
                        corrections.append(dict(group=group,fold=f,regime=name,n_seed_origins=g.size,
                            mean_g=g.mean(),mean_abs_g=abs(g).mean(),positive=(g>0).mean(),
                            near_lower=(g<=-.95*BOUND).mean(),near_upper=(g>=.95*BOUND).mean(),
                            min_multiplier=mult.min(),p05=np.quantile(mult,.05),median=np.median(mult),
                            p95=np.quantile(mult,.95),max_multiplier=mult.max()))
    for name,items in [('coefficients',coefficients),('contributions',shares),('corrections',corrections),('trials',trials)]:save(name,items)
    frame=pd.concat(frames,ignore_index=True)
    assert len(frame)==6048 and not frame.duplicated(['group','Date']).any()
    frame.to_csv(PRIVATE/'forecasts.csv',index=False)
    return frame


def masks(block):
    yield 'all',np.ones(len(block),dtype=bool)
    for k in ['low','medium','high']:yield k,(block.regime==k).to_numpy()
    yield 'extreme',block.extreme.to_numpy()


def describe(frame):
    scores=[]; regimes=[]; seeds=[]; refs=[]
    for group,b in frame.groupby('group'):
        for fold in range(5):
            z=b[b.fold==fold] if fold else b
            y=z.actual.to_numpy()
            scores.append(dict(group=group,fold=fold,**metrics(y,z.ensemble.to_numpy())))
            if group!='P2':
                for s in P['seeds']:seeds.append(dict(group=group,fold=fold,seed=s,**metrics(y,z[str(s)].to_numpy())))
        for name,mask in masks(b):
            z=b[mask];y=z.actual.to_numpy();pred=z.ensemble.to_numpy();e=y-pred
            regimes.append(dict(group=group,regime=name,n=len(z),**metrics(y,pred),
                seed_sd=z[list(map(str,P['seeds']))].std(axis=1).mean() if group!='P2' else np.nan,
                p95_absolute=np.quantile(abs(e),.95),p99_under=np.quantile(e,.99),worst_under=e.max(),
                severe_under=(pred<.5*y).sum()))
    b=frame[frame.group=='P0'].reset_index(drop=True)
    references(b)
    for name,z,col in [('Ridge',load_ridge_reference(),'prediction'),
        ('XGBoost tuned',read(ROOT/'results/tables/xgboost/xgb_tuned_predictions.csv'),'prediction'),
        ('Conventional MLP',b,'ensemble'),('Conventional LSTM D3',read(OUT/'private/d3/forecasts.csv'),'LSTM'),
        ('Rematched LSTM D4',read(OUT/'private/d4/forecasts.csv').query("group=='L1' and phase=='tuned'"),'ensemble')]:
        z=z.assign(Date=pd.to_datetime(z.Date))
        for k in ['Date','fold','actual']:np.testing.assert_array_equal(b[k],z[k])
        refs.append(dict(model=name,**metrics(b.actual.to_numpy(),z[col].to_numpy())))
    for name,v in [('scores',scores),('regimes',regimes),('seeds',seeds),('references',refs)]:save(name,v)

def inference(frame):
    base=frame[frame.group=="P4"]
    pos=base.session_position.to_numpy()
    fold=base.fold.to_numpy()
    def losses(block):
        y=block.actual.to_numpy()
        p=block.ensemble.to_numpy()
        return np.column_stack([(y-p)**2,abs(y-p),qlike_series(y,np.maximum(p,1e-6))])
    b=losses(base)
    dist=abs(pos[:,None]-pos)
    bounds=np.flatnonzero((np.diff(pos)!=1)|(np.diff(fold)!=0))+1
    tests,intervals=[],[]
    for g in ["P3","P5","P2","P1"]:
        group=frame[frame.group==g]
        for col in ("Date","actual","fold","session_position"):
            np.testing.assert_array_equal(group[col],base[col])
        a=losses(group)
        for lag in HAC_LAGS:
            kernel=np.maximum(0,1-dist/(lag+1))
            for i,loss in enumerate(("SE","AE","QLIKE")):
                diff=b[:,i]-a[:,i]
                stat,pval=dm_test(diff,lag,pos)
                z=diff-diff.mean()
                alt=diff.sum()/np.sqrt(z@kernel@z)
                np.testing.assert_allclose([stat,pval],[alt,2*norm.sf(abs(alt))],atol=1e-12)
                tests.append(dict(group=g,loss=loss,lag=lag,mean_difference=diff.mean(),statistic=stat,p=pval))
        for length in BLOCK_LENGTHS:
            matrix=np.column_stack([b,a])
            means=block_means(matrix,fold,length,pos)
            rng=np.random.default_rng(SEED)
            groups=[]
            for run in np.split(np.arange(len(pos)),bounds):
                w=min(length,len(run))
                starts=rng.integers(len(run)-w+1,size=(BOOTSTRAP_REPS,int(np.ceil(len(run)/w))))
                groups.append(run[(starts[:,:,None]+np.arange(w)).reshape(BOOTSTRAP_REPS,-1)[:,:len(run)]])
            ix=np.concatenate(groups,axis=1)
            direct=np.column_stack([matrix[ix,i].mean(axis=1) for i in range(6)])
            np.testing.assert_allclose(means,direct,rtol=1e-12,atol=1e-14)
            for mat in (means,direct):mat[:,[0,3]]=np.sqrt(mat[:,[0,3]])
            ci=np.quantile(means[:,:3]-means[:,3:],[.025,.975],axis=0)
            np.testing.assert_allclose(ci,np.quantile(direct[:,:3]-direct[:,3:],[.025,.975],axis=0),atol=1e-12)
            for i,k in enumerate(METRICS):
                intervals.append(dict(group=g,metric=k,block=length,lower=ci[0,i],upper=ci[1,i]))
    tests=pd.DataFrame(tests)
    tests["p_holm"]=holm(tests.p)
    np.testing.assert_allclose(tests.p_holm,multipletests(tests.p,method="holm")[1],atol=1e-14)
    assert len(tests)==48 and len(intervals)==36
    save("dm",tests)
    save("bootstrap",intervals)


if __name__=='__main__':
    frame=collect()
    describe(frame)
    inference(frame)

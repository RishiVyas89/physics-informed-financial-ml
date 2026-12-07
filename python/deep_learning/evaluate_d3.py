"""Audit D3 selections, rebuild aligned forecasts, and calculate aggregate inference."""
import json
import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from evaluate_d1 import METRICS, metrics, read
from run_d3 import DB, OUT, PRIVATE, key, load, settings
from verify_development import DATA_FILE, TARGET, folds, load_matched_data, load_ridge_reference, verify_alignment, OUT as XGB
from validate_xgboost_physics import dm_test, holm, block_means, HAC_LAGS, BLOCK_LENGTHS, BOOTSTRAP_REPS, SEED
from metrics import qlike_series

REFS=["Ridge","XGB fixed","XGB tuned","MLP"]


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f"d3_{name}.csv",index=False)


def collect(p):
    data=load_matched_data()
    raw=pd.read_csv(DATA_FILE,usecols=p["features"])[p["features"]].to_numpy()
    frames,records,ranks,chosen=[],[],[],[]
    db=sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)
    assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
    for f,train,score,inner,val in folds(data):
        def scales(frame):
            ix=np.unique(frame.session_position.to_numpy()[:,None]+np.arange(-19,1))
            x=raw[ix]
            return x.mean(axis=0),x.std(axis=0),frame[TARGET].mean()
        inner_scale,outer_scale=scales(inner),scales(train)
        def get(model,phase,c,s):
            e=load(db,key(f,model,phase,c["id"],s))
            mean,sd,target=(inner_scale if phase=="inner" else outer_scale)
            np.testing.assert_allclose(e["mean"],mean,atol=1e-14,rtol=1e-13)
            np.testing.assert_allclose(e["scale"],sd,atol=1e-14,rtol=1e-13)
            np.testing.assert_allclose(e["target_scale"],target,rtol=1e-15)
            h=e["history"]
            best=e["best"]
            if phase=="inner":
                idx=min(range(len(h)),key=lambda i:h[i][2])
                assert idx+1==best and len(h)==min(200,best+20)
                error=e["pred"].numpy()-val[TARGET].to_numpy()
                np.testing.assert_allclose(np.linalg.norm(error)/np.sqrt(len(error)),h[idx][2],rtol=1e-14)
            records.append(dict(fold=f,model=model,phase=phase,id=c["id"],seed=s,best_epoch=best,
                stop_epoch=len(h),best_validation_rmse=h[best-1][2],last_validation_rmse=h[-1][2],
                overfit=(h[-1][1]<h[best-1][1] and h[-1][2]>h[best-1][2]) if phase=="inner" else None,
                seconds=e["seconds"],steps=e["steps"],peak_MiB=e["peak_MiB"]))
            return e
        candidates=[]
        for c in p["grid"]:
            entries=[get("lstm","inner",c,s) for s in p["seeds"]]
            avg=sum(e["pred"].numpy() for e in entries)/5
            err=avg-val[TARGET].to_numpy()
            candidates.append(dict(**c,ensemble_rmse=np.sqrt(err@err/len(err)),epochs=[e["best"] for e in entries]))
        ordered=sorted(candidates,key=lambda r:(r["ensemble_rmse"],r["parameters"],r["id"]))
        ranks.extend(dict(fold=f,rank=i,**r) for i,r in enumerate(ordered,1))
        w=ordered[0]
        block=score[["Date","session_position",TARGET]].rename(columns={TARGET:"actual"}).assign(fold=f).reset_index(drop=True)
        lo,hi=train.RV22_past.quantile([1/3,2/3])
        block["regime"]=np.select([score.RV22_past<=lo,score.RV22_past<=hi],["low","medium"],default="high")
        block["extreme"]=(score[TARGET].to_numpy()>=train[TARGET].quantile(.95))
        mlp=read(OUT/"private/d1"/f"fold{f}_forecasts.csv")
        mlp.Date=pd.to_datetime(mlp.Date)
        verify_alignment(block,mlp)
        np.testing.assert_array_equal(block.actual,mlp.actual)
        np.testing.assert_array_equal(block.session_position,mlp.session_position)
        block["MLP"]=mlp.ensemble
        for label,display in [("lstm","LSTM"),("flat","Flat")]:
            epochs=w["epochs"] if label=="lstm" else [get(label,"inner",w,s)["best"] for s in p["seeds"]]
            chosen.append(dict(fold=f,model=display,id=w["id"],length=w["length"],hidden=w["hidden"],
                lr=w["lr"],weight_decay=w["weight_decay"],epochs=epochs))
            columns=[]
            for s,budget in zip(p["seeds"],epochs,strict=True):
                e=get(label,"outer",w,s)
                assert e["best"]==len(e["history"])==budget
                col=f"{display}_{s}"
                block[col]=e["pred"].numpy()
                columns.append(col)
            block[display]=block[columns].to_numpy().mean(axis=1)
        frames.append(block)
    assert len(records)==db.execute("SELECT COUNT(*) FROM records").fetchone()[0]==380
    db.close()
    frame=pd.concat(frames,ignore_index=True)
    for label,reference in [("Ridge",load_ridge_reference()),("XGB fixed",read(XGB/"xgb_fixed_predictions.csv")),
                            ("XGB tuned",read(XGB/"xgb_tuned_predictions.csv"))]:
        reference.Date=pd.to_datetime(reference.Date)
        verify_alignment(frame,reference)
        np.testing.assert_array_equal(frame.actual,reference.actual)
        frame[label]=reference.prediction
    assert frame.Date.is_unique and len(frame)==1008 and frame.extreme.sum()==140
    frame.to_csv(PRIVATE/"forecasts.csv",index=False)
    save("trials",records)
    save("configuration_scores",ranks)
    save("selected",chosen)
    return frame


def descriptive(frame,p):
    pooled,folds_,seeds,regimes,dispersion,deltas=[],[],[],[],[],[]
    for f in range(5):
        part=frame if f==0 else frame[frame.fold==f]
        y=part.actual.to_numpy()
        for label in [*REFS,"LSTM","Flat"]:
            row=dict(fold=f,model=label,**metrics(y,part[label].to_numpy()))
            (folds_ if f else pooled).append(row)
        for label in ("LSTM","Flat"):
            for seed in p["seeds"]:
                seeds.append(dict(fold=f,model=label,seed=seed,**metrics(y,part[f"{label}_{seed}"].to_numpy())))
    for g in ("all","low","medium","high","extreme"):
        part=frame if g=="all" else frame[frame.extreme] if g=="extreme" else frame[frame.regime==g]
        for label in [*REFS,"LSTM","Flat"]:
            regimes.append(dict(regime=g,n=len(part),model=label,**metrics(part.actual.to_numpy(),part[label].to_numpy())))
        for label in ("LSTM","Flat"):
            spread=part[[f"{label}_{s}" for s in p["seeds"]]].to_numpy().std(axis=1,ddof=1)
            dispersion.append(dict(regime=g,model=label,mean_seed_sd=spread.mean(),p95_seed_sd=np.quantile(spread,.95)))
    table=pd.DataFrame(pooled).set_index("model")
    for model in ("LSTM","Flat"):
        for ref in REFS+(["Flat"] if model=="LSTM" else []):
            deltas.append(dict(model=model,reference=ref,**{m:100*(table.loc[model,m]/table.loc[ref,m]-1) for m in METRICS}))
    old=read(OUT/"d1_pooled_scores.csv").set_index("model")
    np.testing.assert_allclose(table.loc[REFS,METRICS],old.loc[REFS,METRICS],rtol=1e-13)
    for name,rows in [("pooled",pooled),("folds",folds_),("seeds",seeds),("regimes",regimes),
                      ("dispersion",dispersion),("percent_differences",deltas)]:
        save(name,rows)


def inference(frame):
    pos=frame.session_position.to_numpy()
    fold=frame.fold.to_numpy()
    y=frame.actual.to_numpy()
    def losses(label):
        pred=frame[label].to_numpy()
        return np.column_stack([(pred-y)**2,abs(pred-y),qlike_series(y,np.maximum(pred,1e-6))])
    a=losses("LSTM")
    dist=abs(pos[:,None]-pos)
    bounds=np.flatnonzero((np.diff(pos)!=1)|(np.diff(fold)!=0))+1
    tests,intervals=[],[]
    for ref in REFS:
        b=losses(ref)
        for lag in HAC_LAGS:
            kernel=np.maximum(0,1-dist/(lag+1))
            for i,loss in enumerate(("SE","AE","QLIKE")):
                d=a[:,i]-b[:,i]
                stat,pval=dm_test(d,lag,pos)
                z=d-d.mean()
                alt=d.sum()/np.sqrt(z@kernel@z)
                np.testing.assert_allclose([stat,pval],[alt,2*norm.sf(abs(alt))],atol=1e-12)
                tests.append(dict(reference=ref,loss=loss,lag=lag,mean_difference=d.mean(),statistic=stat,p=pval))
        for length in BLOCK_LENGTHS:
            mat=np.column_stack([a,b])
            means=block_means(mat,fold,length,pos)
            rng=np.random.default_rng(SEED)
            indices=[]
            for run in np.split(np.arange(len(pos)),bounds):
                w=min(length,len(run))
                starts=rng.integers(len(run)-w+1,size=(BOOTSTRAP_REPS,int(np.ceil(len(run)/w))))
                indices.append(run[(starts[:,:,None]+np.arange(w)).reshape(BOOTSTRAP_REPS,-1)[:,:len(run)]])
            ix=np.concatenate(indices,axis=1)
            direct=np.column_stack([mat[ix,i].mean(axis=1) for i in range(6)])
            for arr in (direct,means):
                arr[:,[0,3]]=np.sqrt(arr[:,[0,3]])
            ci=np.quantile(means[:,:3]-means[:,3:],[.025,.975],axis=0)
            np.testing.assert_allclose(ci,np.quantile(direct[:,:3]-direct[:,3:],[.025,.975],axis=0),atol=1e-12,rtol=1e-12)
            for i,m in enumerate(METRICS):
                intervals.append(dict(reference=ref,metric=m,block=length,lower=ci[0,i],upper=ci[1,i]))
    tests=pd.DataFrame(tests)
    tests["p_holm"]=holm(tests.p)
    np.testing.assert_allclose(tests.p_holm,multipletests(tests.p,method="holm")[1],atol=1e-14)
    assert len(tests)==48 and len(intervals)==36
    save("dm",tests)
    save("bootstrap",intervals)


if __name__=="__main__":
    p,_=settings()
    frame=collect(p)
    descriptive(frame,p)
    inference(frame)
    print("Verified 380 records, 64 ranked candidates, all metrics, 48 tests and 36 intervals.")

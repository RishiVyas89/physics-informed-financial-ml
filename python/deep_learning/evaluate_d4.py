"""Audit matched forecasts and publish D4 aggregate results."""
import json
import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from evaluate_d1 import METRICS,metrics,read
from metrics import qlike_series
from run_d3 import key,load
from run_d4 import DB,settings
from verify_d4_design import OUT,ROOT,PRIVATE,GROUPS,IDS,TARGET,folds,load_matched_data,references
from validate_xgboost_physics import RIDGE,dm_test,holm,block_means,BLOCK_LENGTHS,BOOTSTRAP_REPS,SEED,HAC_LAGS


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f"d4_{name}.csv",index=False)


def collect(p):
    db=sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)
    assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
    trials,ranks,selected,frames,curves=[],[],[],[],[]
    seeds=p["shared_d3_policy"]["seeds"]
    for f,train,score,inner,val in folds(load_matched_data()):
        train=train.iloc[19:]
        inner=inner.iloc[19:]
        y=val[TARGET].to_numpy()
        def get(group,phase,c,s):
            e=load(db,key(f,group,phase,c["id"],s))
            h=e["history"]
            best=e["best"]
            assert len(h)*int(np.ceil(len(inner if phase=="inner" else train)/64))==e["steps"]
            if phase=="inner":
                b=min(range(len(h)),key=lambda j:h[j][2])
                assert best==b+1 and len(h)==min(200,best+20)
                np.testing.assert_allclose(np.linalg.norm(e["pred"].numpy()-y)/np.sqrt(len(y)),h[b][2],rtol=1e-14)
            trials.append(dict(fold=f,group=group,phase=phase,id=c["id"],seed=s,best_epoch=best,
                stop_epoch=len(h),best_validation_rmse=h[best-1][2],last_validation_rmse=h[-1][2],
                train_mse_first=h[0][1],train_mse_best=h[best-1][1],train_mse_last=h[-1][1],
                late_overfit=(h[-1][1]<h[best-1][1] and h[-1][2]>h[best-1][2]) if phase=="inner" else None,
                validation_first=h[0][2],steps=e["steps"],seconds=e["seconds"],peak_MiB=e["peak_MiB"]))
            return e
        for group,cols in GROUPS.items():
            candidates=[]
            for c in p["grid"]:
                entries=[get(group,"inner",c,s) for s in seeds]
                err=sum(e["pred"].numpy() for e in entries)/len(seeds)-y
                h=c["hidden"]
                candidates.append(dict(**c,parameters=4*h*(len(cols)+h+2)+h+1,epochs=[e["best"] for e in entries],
                                       ensemble_rmse=np.sqrt(err@err/len(y))))
            order=sorted(candidates,key=lambda r:(r["ensemble_rmse"],r["parameters"],r["id"]))
            ranks.extend(dict(fold=f,group=group,rank=i,**r) for i,r in enumerate(order,1))
            w=order[0]
            if group=="L1":baseline=w
            for epoch,loss,rmse in load(db,key(f,group,"inner",w["id"],seeds[0]))["history"]:
                curves.append(dict(fold=f,group=group,seed=seeds[0],id=w["id"],epoch=epoch,train_scaled_mse=loss,validation_rmse=rmse))
            policies=[("tuned",w)] if group=="L1" else [("tuned",w),("controlled",baseline)]
            for phase,c in policies:
                block=score[["Date","session_position",TARGET]].rename(columns={TARGET:"actual"}).assign(
                    fold=f,group=group,phase=phase).reset_index(drop=True)
                lo,hi=train.RV22_past.quantile([1/3,2/3])
                block["regime"]=np.select([score.RV22_past<=lo,score.RV22_past<=hi],["low","medium"],default="high")
                block["extreme"]=score[TARGET].to_numpy()>=train[TARGET].quantile(.95)
                h=c["hidden"]
                selected.append(dict(fold=f,group=group,phase=phase,id=c["id"],length=c["length"],hidden=h,
                    lr=c["lr"],weight_decay=c["weight_decay"],epochs=c["epochs"],parameters=4*h*(len(cols)+h+2)+h+1))
                for s,budget in zip(seeds,c["epochs"],strict=True):
                    e=get(group,phase,c,s)
                    assert budget==e["best"]==len(e["history"])
                    block[str(s)]=e["pred"].numpy()
                block["ensemble"]=block[list(map(str,seeds))].to_numpy().mean(axis=1)
                frames.append(block)
    assert len(trials)==db.execute("SELECT COUNT(*) FROM records").fetchone()[0]==1780
    assert len(ranks)==320 and len(selected)==36
    db.close()
    for name,rows in [("trials",trials),("rankings",ranks),("selected",selected),("winner_curves",curves)]:
        save(name,rows)
    frame=pd.concat(frames,ignore_index=True)
    assert len(frame)==9*1008 and not frame.duplicated(["group","phase","Date"]).any()
    frame.to_csv(PRIVATE/"forecasts.csv",index=False)
    return frame


def describe(frame,seeds):
    scores,seed_scores,regimes,disp,tails=[],[],[],[],[]
    base=frame[frame.group=="L1"]
    for (g,phase),part in frame.groupby(["group","phase"],sort=False):
        for f in range(5):
            block=part if not f else part[part.fold==f]
            ref=base if not f else base[base.fold==f]
            v=metrics(block.actual.to_numpy(),block.ensemble.to_numpy())
            b=metrics(ref.actual.to_numpy(),ref.ensemble.to_numpy())
            scores.append(dict(group=g,phase=phase,fold=f,**v,**{k+"_pct":100*(v[k]/b[k]-1) for k in METRICS}))
            for s in seeds:
                seed_scores.append(dict(group=g,phase=phase,fold=f,seed=s,**metrics(block.actual.to_numpy(),block[str(s)].to_numpy())))
        for regime in ("all","low","medium","high","extreme"):
            z=part if regime=="all" else part[part.extreme] if regime=="extreme" else part[part.regime==regime]
            y=z.actual.to_numpy()
            pred=z.ensemble.to_numpy()
            sd=z[list(map(str,seeds))].to_numpy().std(axis=1,ddof=1)
            err=y-pred
            descriptor=dict(group=g,phase=phase,regime=regime,n=len(z))
            regimes.append(dict(**descriptor,**metrics(y,pred)))
            disp.append(dict(**descriptor,mean_sd=sd.mean(),p95_sd=np.quantile(sd,.95)))
            tails.append(dict(**descriptor,abs_p95=np.quantile(abs(err),.95),abs_p99=np.quantile(abs(err),.99),
                              worst_abs=abs(err).max(),under_p99=np.quantile(err,.99),worst_under=err.max()))
    for name,rows in [("scores",scores),("seeds",seed_scores),("regimes",regimes),("dispersion",disp),("tails",tails)]:
        save(name,rows)


def cross_family(frame):
    base=frame[frame.group=="L1"].reset_index(drop=True)
    references(base)
    y=base.actual.to_numpy()
    old=read(OUT/"private/d3/forecasts.csv")
    current=metrics(y,base.ensemble.to_numpy())
    previous=metrics(y,old.LSTM.to_numpy())
    save("baseline_comparison",[dict(metric=k,D3=previous[k],matched_L1=current[k],
         change_pct=100*(current[k]/previous[k]-1)) for k in METRICS])
    mlp=read(OUT/"private/d2/forecasts.csv")
    xgb=read(ROOT/"results/tables/xgboost/physics/predictions.csv")
    ridge=[read(ROOT/f"results/tables/{d}/{n}_walk_forward_predictions.csv") for d,n in
           [("diffusion_combined","diffusion"),("physics_combined","physics")]]
    rows=[]
    for g,i in zip(GROUPS,IDS,strict=True):
        r=next(a for a in ridge if RIDGE[i-1] in set(a.model))
        groups=[("Ridge",r[r.model==RIDGE[i-1]],"prediction"),("XGBoost",xgb[xgb.model==f"X{i}"],"prediction"),
                ("MLP",mlp[(mlp.phase=="tuned")&(mlp.model==f"M{i}")],"ensemble"),
                ("LSTM",frame[(frame.phase=="tuned")&(frame.group==g)],"ensemble")]
        for family,data,col in groups:
            data=data.sort_values("Date")
            np.testing.assert_array_equal(pd.to_datetime(data.Date),base.Date)
            np.testing.assert_array_equal(data.fold,base.fold)
            np.testing.assert_array_equal(data.actual,y)
            rows.append(dict(group=g,family=family,**metrics(y,data[col].to_numpy())))
    table=pd.DataFrame(rows)
    for k in METRICS:
        table[k+"_pct"]=100*(table[k]/table.groupby("family")[k].transform("first")-1)
    save("cross_family",table)


def inference(frame):
    base=frame[frame.group=="L1"]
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
    for g in list(GROUPS)[1:]:
        group=frame[(frame.phase=="tuned")&(frame.group==g)]
        for col in ("Date","actual","fold","session_position"):
            np.testing.assert_array_equal(group[col],base[col])
        a=losses(group)
        for lag in HAC_LAGS:
            kernel=np.maximum(0,1-dist/(lag+1))
            for i,loss in enumerate(("SE","AE","QLIKE")):
                diff=a[:,i]-b[:,i]
                stat,pval=dm_test(diff,lag,pos)
                z=diff-diff.mean()
                alt=diff.sum()/np.sqrt(z@kernel@z)
                np.testing.assert_allclose([stat,pval],[alt,2*norm.sf(abs(alt))],atol=1e-12)
                tests.append(dict(group=g,loss=loss,lag=lag,mean_difference=diff.mean(),statistic=stat,p=pval))
        for length in BLOCK_LENGTHS:
            matrix=np.column_stack([a,b])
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


if __name__=="__main__":
    p,_,_=settings()
    frame=collect(p)
    describe(frame,p["shared_d3_policy"]["seeds"])
    cross_family(frame)
    inference(frame)
    print("All rankings, settings, epochs, metrics and inference checks passed.")

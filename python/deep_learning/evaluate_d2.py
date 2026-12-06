"""Audit D2 archives and export aggregate ablation results."""
import json
import subprocess
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from evaluate_d1 import metrics, METRICS, read
from mlp import build, configure, predict, rank
from run_d2 import DB, OUT, PRIVATE, ROOT, cached, context, database, digest, grids, inherited
from verify_development import TARGET, folds, load_matched_data, verify_alignment
from validate_xgboost_physics import (
    RIDGE, block_means, dm_test, holm, HAC_LAGS, BLOCK_LENGTHS, BOOTSTRAP_REPS, SEED,
)
from walk_forward_xgboost import POSITIVE_FLOOR
from metrics import qlike_series


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/f"d2_{name}.csv",index=False)


def audit_fits(conn,freeze,p,data):
    ensemble_frames=[]
    trials,configs,chosen,outer=[],[],[],[]
    for fold,train,score,inner,val in folds(data):
        origin=score[["Date",TARGET,"session_position"]].rename(columns={TARGET:"actual"}).assign(fold=fold).reset_index(drop=True)
        original=read(OUT/"private/d1"/f"fold{fold}_forecasts.csv")
        original.Date=pd.to_datetime(original.Date)
        verify_alignment(original,origin)
        np.testing.assert_array_equal(original.actual,origin.actual)
        np.testing.assert_array_equal(original.session_position,origin.session_position)
        thresholds=train.RV22_past.quantile([1/3,2/3]).to_numpy()
        origin["regime"]=np.select([score.RV22_past<=thresholds[0],score.RV22_past<=thresholds[1]],["low","medium"],default="high")
        origin["extreme"]=(score[TARGET]>=train[TARGET].quantile(.95)).to_numpy()
        axes=["ensemble",*map(str,p["seeds"])]
        for phase in ("tuned","controlled"):
            frame=origin.assign(phase=phase,model="M1")
            frame[axes]=original[axes]
            np.testing.assert_array_equal(frame.ensemble,frame[axes[1:]].to_numpy().mean(axis=1))
            ensemble_frames.append(frame)
        archived=json.loads((OUT/"private/d1"/f"fold{fold}_selected.json").read_text())
        for model,columns in list(freeze["features"].items())[1:]:
            grid=grids(columns,p)
            selected,control_epochs=inherited(grid,archived,p)
            vy=val[TARGET].to_numpy()
            scores=[]
            for g in grid:
                forecasts=[]
                epochs={}
                for seed in p["seeds"]:
                    entry=cached(conn,("inner",model,fold,g["id"],seed))
                    pred=entry["prediction"].numpy()
                    h=np.array(entry["history"])
                    s=entry["stats"]
                    best=np.argmin(h[:,2])
                    assert best+1==s["best_epoch"] and len(h)==s["stop_epoch"]==min(200,best+21)
                    assert s["steps"]==len(h)*int(np.ceil(len(inner)/64))
                    np.testing.assert_allclose(np.sqrt(((pred-vy)**2).mean()),h[best,2],atol=1e-15)
                    assert s["finite"] and np.isfinite(pred).all() and np.isfinite(h).all()
                    forecasts.append(pred)
                    epochs[seed]=int(best+1)
                    trials.append(dict(model=model,fold=fold,seed=seed,**g,**s,
                        overfit=h[-1,1]<h[best,1] and h[-1,2]>h[best,2]))
                mean=sum(forecasts)/5
                scores.append(dict(g,ensemble_rmse=float(np.sqrt(((mean-vy)**2).mean())),epochs=epochs))
            ordering=rank(scores)
            winner=ordering[0]
            configs.extend(dict(model=model,fold=fold,rank=i,**g) for i,g in enumerate(ordering,1))
            for phase,g,epochs in [("tuned",winner,winner["epochs"]),("controlled",selected,control_epochs)]:
                chosen.append(dict(model=model,fold=fold,phase=phase,**dict(g,epochs=epochs)))
                tx=train[columns].to_numpy()
                raw=score[columns].to_numpy()
                mean=tx.mean(axis=0)
                var=tx.var(axis=0)
                sd=np.sqrt(var)
                target_scale=train[TARGET].to_numpy().mean()
                frame=origin.assign(phase=phase,model=model)
                for seed,epoch in epochs.items():
                    entry=cached(conn,(phase,model,fold,g["id"],seed))
                    s=entry["stats"]
                    assert s["finite"] and s["stop_epoch"]==epoch and s["steps"]==epoch*int(np.ceil(len(train)/64))
                    np.testing.assert_allclose(entry["mean"],mean,rtol=1e-13,atol=1e-15)
                    np.testing.assert_allclose(entry["scale"],sd,rtol=1e-13,atol=1e-15)
                    assert entry["target_scale"]==target_scale
                    net=build(len(columns),g)
                    net.load_state_dict(entry["weights"])
                    inputs=((raw-entry["mean"].numpy())/entry["scale"].numpy()).astype(np.float32)
                    forecast=predict(net,torch.from_numpy(inputs),target_scale)
                    np.testing.assert_array_equal(forecast,entry["prediction"].numpy())
                    frame[str(seed)]=forecast
                    outer.append(dict(model=model,phase=phase,fold=fold,candidate=g["id"],seed=seed,**s))
                frame["ensemble"]=frame[axes[1:]].to_numpy().mean(axis=1)
                ensemble_frames.append(frame)
    assert len(trials)==2880 and len(configs)==576 and len(chosen)==72 and len(outer)==360
    save("trials",trials)
    save("configuration_scores",configs)
    save("selected",chosen)
    save("runtime",outer)
    frame=pd.concat(ensemble_frames,ignore_index=True)
    assert len(frame)==20160 and not frame.duplicated(["phase","model","Date"]).any()
    frame.to_csv(PRIVATE/"forecasts.csv",index=False)
    long=frame.melt(id_vars=["phase","model","Date","fold","actual"],
                    value_vars=["ensemble",*map(str,p["seeds"])],
                    var_name="member",value_name="prediction")
    long.loc[long.prediction<POSITIVE_FLOOR].to_csv(PRIVATE/"floored.csv",index=False)
    return frame


def comparisons(frames,protocol):
    pooled,folds,regimes,seeds,disp,tails=[],[],[],[],[],[]
    seeds_cols=list(map(str,protocol["seeds"]))
    for (phase,model),group in frames.groupby(["phase","model"],sort=False):
        descriptor=dict(phase=phase,model=model)
        y=group.actual.to_numpy()
        p=group.ensemble.to_numpy()
        pooled.append(dict(**descriptor,**metrics(y,p)))
        for fold,part in group.groupby("fold"):
            folds.append(dict(**descriptor,fold=fold,**metrics(part.actual.to_numpy(),part.ensemble.to_numpy())))
        for seed in seeds_cols:
            seeds.append(dict(**descriptor,seed=seed,**metrics(y,group[seed].to_numpy())))
        for regime in ["all","low","medium","high","extreme"]:
            g=group if regime=="all" else group[group.extreme if regime=="extreme" else group.regime.eq(regime)]
            e=g.actual.to_numpy()-g.ensemble.to_numpy()
            dispersion=g[seeds_cols].to_numpy().std(axis=1,ddof=1)
            regimes.append(dict(**descriptor,regime=regime,n=len(g),**metrics(g.actual.to_numpy(),g.ensemble.to_numpy())))
            disp.append(dict(**descriptor,regime=regime,n=len(g),mean_sd=dispersion.mean(),p95_sd=np.quantile(dispersion,.95)))
            tails.append(dict(**descriptor,regime=regime,abs_p95=np.quantile(abs(e),.95),
                abs_p99=np.quantile(abs(e),.99),abs_max=abs(e).max(),under_p99=np.quantile(e,.99),worst_under=e.max()))
    seed_summary=pd.DataFrame(seeds).groupby(["phase","model"])[METRICS].agg(["mean","std","min","max"])
    seed_summary.columns=["_".join(x) for x in seed_summary.columns]
    seed_summary=seed_summary.reset_index()
    fold_table=pd.DataFrame(folds)
    base_fold=fold_table[fold_table.model=="M1"].set_index(["phase","fold"])
    matched_base=base_fold.reindex(pd.MultiIndex.from_frame(fold_table[["phase","fold"]]))
    for k in METRICS:
        seed_summary[f"{k}_range"]=seed_summary[f"{k}_max"]-seed_summary[f"{k}_min"]
    scores=pd.DataFrame(pooled)
    for k in METRICS:
        baseline=scores.groupby("phase")[k].transform("first")
        scores[f"{k}_delta"]=scores[k]-baseline
        scores[f"{k}_pct"]=100*(scores[k]/baseline-1)
        fold_table[f"{k}_delta"]=fold_table[k]-matched_base[k].to_numpy()
        fold_table[f"{k}_pct"]=100*(fold_table[k]/matched_base[k].to_numpy()-1)
        seed_summary[f"{k}_ensemble_vs_seed_mean_pct"]=100*(
            seed_summary.merge(scores,on=["phase","model"],validate="one_to_one")[k]/seed_summary[f"{k}_mean"]-1)
    for name,rows in dict(pooled_scores=scores,fold_scores=fold_table,regimes=regimes,seed_scores=seeds,
                          seed_summary=seed_summary,dispersion=disp,tails=tails).items():
        save(name,rows)


def cross_family(frame):
    base=ROOT/"results/tables"
    ridge_sources=[read(base/f"{folder}/{prefix}_walk_forward_predictions.csv")
                   for folder,prefix in [("physics_combined","physics"),("diffusion_combined","diffusion")]]
    xgb=read(base/"xgboost/physics/predictions.csv")
    rows=[]
    for i,label in enumerate(RIDGE,1):
        model=f"M{i}"
        g=frame[(frame.phase=="tuned")&(frame.model==model)].reset_index(drop=True)
        archive=next(r for r in reversed(ridge_sources) if label in set(r.model))
        for family,raw in [("Ridge",archive[archive.model==label]),("XGBoost",xgb[xgb.model==f"X{i}"])]:
            ref=raw.sort_values("Date").reset_index(drop=True)
            ref.Date=pd.to_datetime(ref.Date)
            verify_alignment(g,ref)
            np.testing.assert_array_equal(g.actual,ref.actual)
            rows.append(dict(model=model,family=family,**metrics(g.actual.to_numpy(),ref.prediction.to_numpy())))
        rows.append(dict(model=model,family="MLP",**metrics(g.actual.to_numpy(),g.ensemble.to_numpy())))
    assert len(rows)==30
    save("cross_family",rows)


def inference(frame):
    def losses(g):
        p=g.ensemble.to_numpy()
        y=g.actual.to_numpy()
        return np.column_stack([(p-y)**2,abs(p-y),qlike_series(y,np.maximum(p,POSITIVE_FLOOR))])
    base=frame[(frame.phase=="tuned")&(frame.model=="M1")].reset_index(drop=True)
    pos=base.session_position.to_numpy()
    fold=base.fold.to_numpy()
    distance=abs(pos[:,None]-pos)
    bounds=np.flatnonzero((np.diff(pos)!=1)|(np.diff(fold)!=0))+1
    tests,intervals=[],[]
    for i in range(2,11):
        name=f"M{i}"
        g=frame[(frame.phase=="tuned")&(frame.model==name)].reset_index(drop=True)
        verify_alignment(g,base)
        a,b=losses(g),losses(base)
        for lag in HAC_LAGS:
            kernel=np.maximum(1-distance/(lag+1),0)
            for j,label in enumerate(["se","ae","qlike"]):
                d=a[:,j]-b[:,j]
                dm,p=dm_test(d,lag,pos)
                z=d-d.mean()
                independent=d.sum()/np.sqrt(z@kernel@z)
                np.testing.assert_allclose([dm,p],[independent,2*norm.sf(abs(independent))],atol=1e-12)
                tests.append(dict(model=name,loss=label,lag=lag,mean_loss_difference=d.mean(),dm=dm,p=p))
        for length in BLOCK_LENGTHS:
            matrix=np.column_stack([a,b])
            means=block_means(matrix,fold,length,pos)
            rng=np.random.default_rng(SEED)
            groups=[]
            for run in np.split(np.arange(len(base)),bounds):
                width=min(length,len(run))
                starts=rng.integers(len(run)-width+1,size=(BOOTSTRAP_REPS,int(np.ceil(len(run)/width))))
                groups.append(run[(starts[:,:,None]+np.arange(width)).reshape(BOOTSTRAP_REPS,-1)[:,:len(run)]])
            ix=np.concatenate(groups,axis=1)
            for j in range(6):
                np.testing.assert_allclose(means[:,j],matrix[ix,j].mean(axis=1),atol=1e-14,rtol=1e-12)
            means[:,[0,3]]=np.sqrt(means[:,[0,3]])
            for metric,delta in zip(METRICS,(means[:,:3]-means[:,3:]).T,strict=True):
                lo,hi=np.quantile(delta,[.025,.975])
                intervals.append(dict(model=name,metric=metric,block=length,lower=lo,upper=hi))
    tests=pd.DataFrame(tests)
    tests["p_holm"]=holm(tests.p)
    np.testing.assert_allclose(tests.p_holm,multipletests(tests.p,method="holm")[1],atol=1e-14)
    assert len(tests)==108 and len(intervals)==81
    save("dm",tests)
    save("bootstrap",intervals)


def main():
    freeze,protocol,signature=context()
    configure(protocol)
    if not DB.is_file():
        raise FileNotFoundError(DB)
    conn=database(DB,signature)
    assert conn.execute("SELECT COUNT(*) FROM fits").fetchone()[0]==3240
    frame=audit_fits(conn,freeze,protocol,load_matched_data())
    conn.close()
    assert frame[frame.extreme].groupby(["phase","model"]).size().eq(140).all()
    comparisons(frame,protocol)
    cross_family(frame)
    inference(frame)
    baseline=json.loads((OUT/"original_environment.json").read_text())
    assert all(digest(ROOT/f)==h for f,h in baseline["sha256"].items())
    assert subprocess.check_output([str(ROOT/".venv/Scripts/python.exe"),"-m","pip","freeze","--all"],
        text=True).splitlines()==baseline["pip_freeze"]
    (OUT/"d2_reproducibility.json").write_text(json.dumps(dict(signature=json.loads(signature),
        database_bytes=DB.stat().st_size,original_environment_preserved=True,
        historical_hashes_verified=len(baseline["sha256"]),counts=dict(inner=2880,outer=360,dm=108,bootstrap=81)),indent=2))
    print("D2 archive, scoring, inference and historical integrity checks passed",flush=True)


if __name__=="__main__":
    main()

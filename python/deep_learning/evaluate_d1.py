"""Audit persisted D1 trials and produce aggregate development comparisons."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from run_d1 import ROOT, OUT, PRIVATE, MODELS, PROTOCOL, load_protocol
from verify_development import (
    DATA_FILE, EXPECTED, OUT as XGB, TARGET, folds, load_matched_data,
    load_ridge_reference, verify_alignment,
)
from metrics import qlike_series
from validate_xgboost_physics import block_means, dm_test, holm, HAC_LAGS, BLOCK_LENGTHS
from walk_forward_xgboost import forecast_scores, POSITIVE_FLOOR

METRICS = ["rmse","mae","qlike"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f"d1_{name}.csv",index=False)


def metrics(y,p):
    scores = forecast_scores(y,p)
    ratio=(y/np.maximum(p,POSITIVE_FLOOR))**2
    independent=[np.sqrt(((y-p)**2).mean()),abs(y-p).mean(),(ratio-np.log(ratio)-1).mean()]
    np.testing.assert_allclose([scores[k] for k in METRICS],independent,rtol=1e-13)
    return dict(**scores,negative_count=int((p<0).sum()))


def inference(y,predictions,fold,positions):
    def losses(p):
        return np.column_stack([(p-y)**2,abs(p-y),qlike_series(y,np.maximum(p,POSITIVE_FLOOR))])
    a=losses(predictions["MLP"])
    distances=abs(positions[:,None]-positions)
    tests, intervals = [], []
    bounds = np.flatnonzero((np.diff(fold)!=0)|(np.diff(positions)!=1))+1
    for name,p in predictions.items():
        if name=="MLP":
            continue
        b=losses(p)
        for lag in HAC_LAGS:
            kernel=np.maximum(1-distances/(lag+1),0)
            for i,metric in enumerate(METRICS):
                d=a[:,i]-b[:,i]
                statistic,pvalue=dm_test(d,lag,positions)
                z=d-d.mean()
                independent=d.sum()/np.sqrt(z@kernel@z)
                np.testing.assert_allclose([statistic,pvalue],[independent,2*norm.sf(abs(independent))],atol=1e-12)
                tests.append(dict(reference=name,metric_loss="se" if metric=="rmse" else metric,lag=lag,
                                  mean_loss_difference=d.mean(),statistic=statistic,p=pvalue))
        for length in BLOCK_LENGTHS:
            matrix=np.column_stack([a,b])
            means=block_means(matrix,fold,length,positions)
            rng=np.random.default_rng(42)
            blocks=[]
            for run in np.split(np.arange(len(y)),bounds):
                width=min(length,len(run))
                draws=rng.integers(len(run)-width+1,size=(5000,int(np.ceil(len(run)/width))))
                blocks.append(run[(draws[:,:,None]+np.arange(width)).reshape(5000,-1)[:,:len(run)]])
            index=np.concatenate(blocks,axis=1)
            direct=np.column_stack([matrix[index,i].mean(axis=1) for i in range(6)])
            np.testing.assert_allclose(means,direct,rtol=1e-12,atol=1e-14)
            means[:,[0,3]]=np.sqrt(means[:,[0,3]])
            delta=means[:,:3]-means[:,3:]
            for i,metric in enumerate(METRICS):
                lower,upper=np.quantile(delta[:,i],[.025,.975])
                intervals.append(dict(reference=name,metric=metric,block=length,lower=lower,upper=upper))
    tests=pd.DataFrame(tests)
    tests["p_holm"]=holm(tests.p)
    np.testing.assert_allclose(tests.p_holm,multipletests(tests.p,method="holm")[1],atol=1e-14)
    assert len(tests)==36 and len(intervals)==27
    save("dm",tests)
    save("bootstrap",intervals)


def main():
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected development input")
    protocol=load_protocol()
    seeds=protocol["seeds"]
    forecasts, trials, grid, runtimes, regimes, curves, selected = [],[],[],[],[],[],{}
    for fold,train,score,inner,val in folds(load_matched_data()):
        prefix=PRIVATE/f"fold{fold}"
        load=lambda suffix: read(prefix.with_name(prefix.name+"_"+suffix+".csv"))
        actual=val[TARGET].to_numpy()
        p=np.load(str(prefix)+"_inner.npy")
        t,g,r,c=map(load,["trials","grid","runtime","curves"])
        winner=json.loads(prefix.with_name(prefix.name+"_selected.json").read_text())
        assert p.shape==(16,5,252) and np.isfinite(p).all()
        assert list(t.seed)==seeds*16 and len(r)==5 and list(r.seed)==seeds
        assert t.finite.all() and r.finite.all() and r.candidate.eq(winner["winner"]["id"]).all()
        assert r.stop_epoch.tolist()==winner["epochs"] and (r.steps==r.stop_epoch*np.ceil(len(train)/64)).all()
        t["train_improved_validation_worsened_after_best"] = False
        for i,candidate in enumerate(protocol["grid"]):
            subset=t[t.id==candidate["id"]]
            assert all(subset[key].eq(value).all() for key,value in candidate.items() if key!="hidden")
            assert subset.hidden.eq(str(candidate["hidden"])).all()
            np.testing.assert_allclose(subset.best_rmse,np.sqrt(((p[i]-actual)**2).mean(axis=1)),atol=1e-15)
            score_value=np.sqrt(((p[i].sum(axis=0)/5-actual)**2).mean())
            np.testing.assert_allclose(g[g.id==candidate["id"]].ensemble_rmse,score_value,atol=1e-15)
            for row in subset.itertuples():
                h=c[(c.id==row.id)&(c.seed==row.seed)]
                assert h.epoch.tolist()==list(range(1,row.stop_epoch+1))
                assert row.best_epoch==h.loc[h.validation_rmse.idxmin(),"epoch"]
                assert row.stop_epoch==min(200,row.best_epoch+20)
                assert row.steps==row.stop_epoch*np.ceil(len(inner)/64)
                best=h[h.epoch==row.best_epoch].iloc[0]
                last=h.iloc[-1]
                t.loc[row.Index,"train_improved_validation_worsened_after_best"] = (
                    last.train_scaled_mse < best.train_scaled_mse and last.validation_rmse > best.validation_rmse
                )
        assert list(g.sort_values(["ensemble_rmse","parameters","id"]).id)==list(g.id)
        assert g.id.iloc[0]==winner["winner"]["id"]
        assert t[t.id==g.id.iloc[0]].best_epoch.tolist()==winner["epochs"]
        pred=load("forecasts")
        pred.Date=pd.to_datetime(pred.Date)
        verify_alignment(pred,score.assign(fold=fold).rename(columns={TARGET:"actual"}).reset_index(drop=True))
        np.testing.assert_array_equal(pred.actual,score[TARGET])
        np.testing.assert_array_equal(pred.session_position,score.session_position)
        saved=np.load(str(prefix)+"_outer.npy")
        np.testing.assert_array_equal(saved.T,pred[list(map(str,seeds))])
        np.testing.assert_array_equal(saved.mean(axis=0),pred.ensemble)
        low,high=train.RV22_past.quantile([1/3,2/3])
        extreme=train[TARGET].quantile(.95)
        labels=np.where(score.RV22_past<=low,"low",np.where(score.RV22_past<=high,"medium","high"))
        regimes.append(pd.DataFrame(dict(regime=labels,extreme=score[TARGET]>=extreme)))
        forecasts.append(pred)
        trials.append(t.assign(fold=fold))
        grid.append(g.assign(fold=fold))
        runtimes.append(r)
        curves.append(c[(c.id==g.id.iloc[0])&(c.seed==seeds[0])].assign(fold=fold))
        selected[str(fold)]=winner
    for name,frames in [("trials",trials),("configuration_scores",grid),("runtime",runtimes),("representative_curves",curves)]:
        save(name,pd.concat(frames,ignore_index=True))
    assert sum(map(len,trials))==320 and sum(map(len,grid))==64 and len(list(MODELS.glob("*.pt")))==20
    (OUT/"d1_selected_parameters.json").write_text(json.dumps(selected,indent=2))
    frame=pd.concat(forecasts,ignore_index=True)
    refs={"Ridge":load_ridge_reference()}
    for label, key in [("XGB fixed","fixed"),("XGB tuned","tuned")]:
        refs[label]=read(XGB/f"xgb_{key}_predictions.csv").assign(Date=lambda df:pd.to_datetime(df.Date))
    for reference in refs.values():
        verify_alignment(frame,reference)
        np.testing.assert_array_equal(frame.actual,reference.actual)
    y=frame.actual.to_numpy()
    models={**{k:r.prediction.to_numpy() for k,r in refs.items()},"MLP":frame.ensemble.to_numpy()}
    baseline=read(XGB/"xgb_tuned_pooled.csv")
    for name,row in zip(refs,baseline.itertuples(),strict=True):
        expected=[getattr(row,k) for k in METRICS]
        observed=forecast_scores(y,models[name])
        np.testing.assert_allclose(expected,[observed[k] for k in METRICS],rtol=1e-12)
    pooled,fold_scores,seed_scores,regime_scores,tails,dispersion=[],[],[],[],[],[]
    seed_matrix=frame[list(map(str,seeds))].to_numpy()
    tags=pd.concat(regimes,ignore_index=True)
    observations=frame[["Date","fold","actual","session_position"]].join(tags)
    for name,prediction in models.items():
        observations[f"{name}_prediction"]=prediction
        observations[f"{name}_error"]=y-prediction
    observations.to_csv(PRIVATE/"regime_and_error_observations.csv",index=False)
    for fold in [0,1,2,3,4]:
        mask=np.ones(len(y),dtype=bool) if fold==0 else frame.fold.to_numpy()==fold
        for name,p in models.items():
            (pooled if fold==0 else fold_scores).append(dict(fold=fold,model=name,**metrics(y[mask],p[mask])))
        for seed,p in zip(seeds,seed_matrix.T,strict=True):
            seed_scores.append(dict(fold=fold,seed=seed,**metrics(y[mask],p[mask])))
    for label in ["low","medium","high","extreme","all"]:
        mask=(tags.extreme if label=="extreme" else tags.regime.eq(label)).to_numpy() if label!="all" else np.ones(len(y),dtype=bool)
        sd=seed_matrix[mask].std(axis=1,ddof=1)
        dispersion.append(dict(regime=label,n=len(sd),mean_sd=sd.mean(),p95_sd=np.quantile(sd,.95)))
        for name,p in models.items():
            regime_scores.append(dict(regime=label,model=name,n=int(mask.sum()),**metrics(y[mask],p[mask])))
            e=y[mask]-p[mask]
            tails.append(dict(regime=label,model=name,abs_p95=np.quantile(abs(e),.95),
                              abs_p99=np.quantile(abs(e),.99),abs_max=abs(e).max(),under_p99=np.quantile(e,.99),
                              worst_under=e.max()))
    raw=np.column_stack([*models.values(),seed_matrix])
    ledger=[]
    for j,name in enumerate([*models,*map(str,seeds)]):
        mask=raw[:,j]<POSITIVE_FLOOR
        ledger.append(frame.loc[mask,["Date","fold","actual"]].assign(model=name,prediction=raw[mask,j]))
    pd.concat(ledger).to_csv(PRIVATE/"floored.csv",index=False)
    seed_summary=pd.DataFrame(seed_scores).groupby("fold")[METRICS].agg(["mean","std","min","max"])
    seed_summary.columns=["_".join(col) for col in seed_summary.columns]
    for metric in METRICS:
        seed_summary[f"{metric}_range"]=seed_summary[f"{metric}_max"]-seed_summary[f"{metric}_min"]
    ensemble_row=pooled[-1]
    deltas=[dict(reference=r["model"],metric=k,difference=ensemble_row[k]-r[k],percent=100*(ensemble_row[k]/r[k]-1))
            for r in pooled[:-1] for k in METRICS]
    for name,rows in [("pooled_scores",pooled),("fold_scores",fold_scores),("seed_scores",seed_scores),
        ("seed_summary",seed_summary.reset_index()),("regimes",regime_scores),("tails",tails),
        ("dispersion",dispersion),("differences",deltas)]:
        save(name,rows)
    inference(y,models,frame.fold.to_numpy(),frame.session_position.to_numpy())
    original=json.loads((OUT/"original_environment.json").read_text())
    # Check committed content across checkouts with different Git line endings.
    for path in original["sha256"]:
        blob = subprocess.check_output(["git","hash-object","--path",path,path],cwd=ROOT)
        reference = subprocess.check_output(["git","rev-parse",protocol["reference_commit"]+":"+path],cwd=ROOT)
        assert blob == reference, path
    frozen=json.loads((OUT/"d0_manifest.json").read_text())
    from importlib.metadata import version
    for pin in frozen["installed"]:
        package, expected = pin.split("==")
        assert version(package)==expected, pin
    manifest=dict(reference_commit=protocol["reference_commit"],protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                  development=frozen["development"],environment=frozen["installed"],python=sys.version,hardware=frozen["hardware"],
                  original_d1_host_available_ram_before_run_bytes=2587365376,seeds=seeds,threads=protocol["threads"],
                  interop_threads=protocol["interop_threads"],artifact_hashes_verified=len(original["sha256"]),
                  counts=dict(inner=320,candidates=64,outer=20,seed_forecasts=len(frame)*5,ensemble=len(frame),dm=36,bootstrap=27),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in PROTOCOL.parent.glob("*.py")})
    (OUT/"d1_reproducibility.json").write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(pooled).to_string(index=False))
    print("Independent scores, rank, dense HAC/Holm, direct bootstrap and integrity checks passed.")


if __name__=="__main__":
    main()

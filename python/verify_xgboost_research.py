"""Verify archived predictions by independent refits, and check paired inference."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

import evaluate_diffusion_combined as diffusion
import evaluate_physics_combined as physics
import walk_forward_pe as ridge_engine
from audit_xgboost_physics import main as check_archives
from evaluate_xgboost_physics import (
    DEST, FEATURES, OUT, PARAMS, TARGET, folds, fit_xgboost, load_matched_data, forecast_scores,
)
from tune_xgboost import SEARCH_GRID, CANDIDATES
from validate_xgboost_physics import RIDGE, BLOCK_LENGTHS, block_means
from walk_forward_xgboost import DATA_FILE


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def predictions(table, fold, name=None):
    rows = table[table.fold == fold]
    if name is not None:
        rows = rows[rows.model == name]
    return rows.sort_values("Date").prediction.to_numpy()


def check_refits():
    matched = load_matched_data()
    configs = {**physics.FEATURE_SETS, **diffusion.FEATURE_SETS}
    legacy = pd.read_csv(physics.DATA_FILE, parse_dates=["Date"])
    assert legacy.Date.max() == matched.Date.max() and set(legacy.split) == {"train", "val", "purged"}
    cols = physics.FEATURE_SETS["E3 All Physics"]
    old = legacy[legacy.split.isin(["train", "val"])].dropna(subset=cols+[TARGET])
    pd.testing.assert_frame_equal(old[["Date", TARGET]+cols].reset_index(drop=True),
                                  matched[["Date", TARGET]+cols], check_exact=True)
    ridge_tables = {}
    for module, prefix in [(physics,"physics"), (diffusion,"diffusion")]:
        ridge_tables[module] = [read(module.OUT / f"{prefix}_walk_forward_{suffix}.csv")
                                for suffix in ["predictions", "folds"]]
    selected = read(DEST / "folds.csv")
    trials = read(OUT / "xgb_tuning_trials.csv")
    x0_config = json.loads((OUT / "xgb_fixed_parameters.json").read_text())
    x1_config = json.loads((OUT / "xgb_tuned_parameters.json").read_text())
    assert x0_config["parameters"] == x1_config["base_parameters"] == PARAMS
    assert x0_config["features"] == x1_config["features"] == FEATURES["X1"]
    assert x1_config["search_grid"] == SEARCH_GRID
    tuned, fixed = (read(DEST / n) for n in ["predictions.csv", "fixed_predictions.csv"])
    x0, x1 = (read(OUT / f"xgb_{k}_predictions.csv") for k in ["fixed", "tuned"])
    for fold, train, score, inner, val in folds(matched):
        for left, right in [(train, score), (inner, val)]:
            assert right.session_position.iloc[0] - left.session_position.iloc[-1] == 6
        t = trials[trials.fold == fold].sort_values("trial")
        assert t[list(SEARCH_GRID)].to_dict("records") == CANDIDATES
        best = t.sort_values(["inner_rmse","max_depth","n_estimators","trial"]).iloc[0]
        assert all(best[k] == v for k,v in x1_config["selected_parameters"][str(fold)].items())
        for name, label in zip(FEATURES, RIDGE):
            cols = FEATURES[name]
            assert set(cols) == set(configs[label]) and len(cols) == len(set(cols))
            row = selected[(selected.model == name) & (selected.fold == fold)].iloc[0]
            params = {k: type(CANDIDATES[0][k])(row[k]) for k in SEARCH_GRID}
            inner_pred = fit_xgboost(inner,cols,params).predict(val[cols]).astype(float)
            np.testing.assert_allclose(np.mean((val[TARGET]-inner_pred)**2)**.5, row.inner_rmse, atol=1e-14, rtol=0)
            for table, settings in [(tuned,params), (fixed,{})]:
                actual = fit_xgboost(train,cols,settings).predict(score[cols]).astype(float)
                np.testing.assert_array_equal(actual, predictions(table, fold, name))
                if name == "X1":
                    np.testing.assert_array_equal(actual,predictions(x1 if settings else x0,fold))
            module = diffusion if label in diffusion.FEATURE_SETS else physics
            archive, ridge_folds = ridge_tables[module]
            alpha = ridge_folds[(ridge_folds.fold == fold) & (ridge_folds.model == label)].alpha.item()
            ridge_cols = configs[label]
            fitted = ridge_engine.fit_ridge(train,ridge_cols,alpha)
            np.testing.assert_allclose(fitted.predict(score[ridge_cols]), predictions(archive,fold,label),atol=2e-14,rtol=0)
        print(f"Fold {fold}: inner winners, archive predictions and feature-matched refits passed",flush=True)


def check_inference():
    orig = load_matched_data().tail(1008)
    pos = orig.session_position.to_numpy()
    tuned = read(DEST/"predictions.csv")
    losses = {}
    for name,label in zip(FEATURES,RIDGE):
        module = diffusion if label in diffusion.FEATURE_SETS else physics
        prefix = "diffusion" if module == diffusion else "physics"
        ridge = read(module.OUT/f"{prefix}_walk_forward_predictions.csv")
        for key,g in [(name,tuned[tuned.model == name]),("R"+name[1:],ridge[ridge.model == label])]:
            g = g.sort_values("Date")
            np.testing.assert_array_equal(g.Date,orig.Date.dt.strftime("%Y-%m-%d"))
            # Earlier Ridge archives store more precision for some target values.
            np.testing.assert_allclose(g.actual,orig[TARGET],atol=1e-15,rtol=0)
            y = orig[TARGET].to_numpy()
            p = g.prediction.to_numpy()
            ratio = (y/np.maximum(p,1e-6))**2
            losses[key] = np.column_stack([(p-y)**2,abs(p-y),ratio-1-np.log(ratio)])
    dm = read(DEST/"dm.csv")
    np.testing.assert_allclose(multipletests(dm.p, method="holm")[1],dm.p_holm_global,atol=1e-14)
    for lag, group in dm.groupby("lag"):
        distances = abs(pos[:,None]-pos)
        kernel = np.maximum(1-distances/(lag+1),0)
        for row in group.itertuples():
            i = ["rmse","mae","qlike"].index(row.metric)
            d = (losses[row.model]-losses[row.reference])[:,i]
            z = d-d.mean()
            stat = d.sum()/np.sqrt(z @ kernel @ z)
            np.testing.assert_allclose([stat,2*norm.sf(abs(stat))],[row.dm,row.p],atol=1e-10)
    fold = np.repeat(np.arange(4),252)
    # Separate direct-index implementation checks every replicate for a nonconstant input.
    sample = losses["X3"]
    for length in BLOCK_LENGTHS:
        rng = np.random.default_rng(42)
        indices = []
        for chunk in np.split(np.arange(len(pos)),np.flatnonzero((np.diff(pos)!=1)|(np.diff(fold)!=0))+1):
            width=min(len(chunk),length)
            starts=rng.integers(len(chunk)-width+1,size=(5000,int(np.ceil(len(chunk)/width))))
            drawn=chunk[(starts[:,:,None]+np.arange(width)).reshape(5000,-1)[:,:len(chunk)]]
            indices.append(drawn)
        ix=np.concatenate(indices,axis=1)
        direct=np.stack([values[ix].mean(axis=1) for values in sample.T],axis=1)
        np.testing.assert_allclose(direct,block_means(sample,fold,length,pos),atol=1e-13)
    print("All 228 HAC/Holm results and direct moving-block calculations passed")
    print("Development data SHA256",hashlib.sha256(DATA_FILE.read_bytes()).hexdigest())


def check_diagnostics():
    actual = np.array([.01, .02, .03, .04])
    raw = np.array([-.001, 0, 1e-6, .05])
    result = forecast_scores(actual, raw)
    ratio = (actual / np.maximum(raw, 1e-6))**2
    assert result["qlike_floor_count"] == 2
    np.testing.assert_allclose([result[k] for k in ["rmse","mae","qlike"]],
                               [np.sqrt(np.mean((actual-raw)**2)), np.mean(abs(actual-raw)),
                                np.mean(ratio-1-np.log(ratio))])
    regimes = read(DEST / "regime_observations.csv")
    data = load_matched_data()
    for f,train,score,_,_ in folds(data):
        cuts = np.quantile(train.RV22_past, [1/3,2/3])
        extreme = np.quantile(train[TARGET], .95)
        labels = np.where(score.RV22_past<=cuts[0],"low",np.where(score.RV22_past<=cuts[1],"medium","high"))
        for name in FEATURES:
            group = regimes[(regimes.fold==f)&(regimes.model==name)]
            np.testing.assert_allclose(group[["low_cut","high_cut","extreme_cut"]].drop_duplicates().to_numpy(),
                                       [[*cuts,extreme]],atol=1e-15)
            for label in ["low","medium","high","extreme realized"]:
                mask = score[TARGET]>=extreme if label=="extreme realized" else labels==label
                np.testing.assert_array_equal(group[group.regime==label].Date,score.loc[mask,"Date"].dt.strftime("%Y-%m-%d"))
    print("Positive-floor boundary and all regime memberships passed")


if __name__ == "__main__":
    check_archives()
    check_refits()
    check_inference()
    check_diagnostics()

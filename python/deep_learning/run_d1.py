"""Run or replay D1. All observation-level outputs and fitted state stay private."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from mlp import configure, ensemble, fit, predict, preprocess, rank, rmse, tensor
from verify_development import DATA_FILE, EXPECTED, FEATURES, TARGET, folds, load_matched_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/tables/deep_learning"
PRIVATE = OUT / "private/d1"
MODELS = ROOT / "results/models/deep_learning/d1"
PROTOCOL = Path(__file__).with_name("d1_protocol.json")


def load_protocol():
    return json.loads(PROTOCOL.read_text())


def inner_search(x, y, vx, vy, protocol, candidates):
    prep = preprocess(x, y)
    val = tensor(prep[0], vx)
    for candidate in candidates:
        predictions, trials, histories = [], [], []
        for seed in protocol["seeds"]:
            model, history, stats = fit(x,y,prep,candidate,seed,protocol,validation=(vx,vy))
            predictions.append(predict(model,val,prep[1]))
            trials.append(dict(**candidate,seed=seed,**stats))
            histories.extend((candidate["id"],seed,*row) for row in history)
        yield dict(**candidate,ensemble_rmse=rmse(vy,ensemble(predictions))), trials, histories, predictions


def outer_refit(x,y,prep,candidate,trials,protocol):
    for trial in trials:
        model, history, stats = fit(x,y,prep,candidate,trial["seed"],protocol,epochs=trial["best_epoch"])
        yield trial["seed"], model, history, stats


def run_fold(fold, train, score, inner, val, protocol, replay):
    features = protocol["features"]
    def xy(rows):
        return rows[features].to_numpy(),rows[TARGET].to_numpy()
    x,y = xy(inner)
    vx,vy = xy(val)
    tx,ty = xy(train)
    sx,sy = xy(score)
    selected_path = PRIVATE / f"fold{fold}_selected.json"
    archived = json.loads(selected_path.read_text()) if replay else None
    candidates = [g for g in protocol["grid"] if not replay or g["id"]==archived["winner"]["id"]]
    start = time.perf_counter()
    results = list(inner_search(x,y,vx,vy,protocol,candidates))
    ranked = rank([result[0] for result in results])
    winner = ranked[0]
    chosen = next(result for result in results if result[0]==winner)
    tuning_seconds = time.perf_counter()-start
    prep = preprocess(tx,ty)
    score_tensor = tensor(prep[0],sx)
    predictions, runtimes, outer_histories = [], [], []
    for seed,model,history,stats in outer_refit(tx,ty,prep,winner,chosen[1],protocol):
        start = time.perf_counter()
        pred = predict(model,score_tensor,prep[1])
        inference = (time.perf_counter()-start)*1000
        predictions.append(pred)
        model_path = MODELS / f"fold{fold}_seed{seed}.pt"
        if replay:
            saved = torch.load(model_path,weights_only=True)
            assert (saved["seed"],saved["candidate"],saved["epochs"],saved["features"]) == (
                seed,winner["id"],stats["stop_epoch"],features)
            for key,value in model.state_dict().items():
                assert torch.equal(value,saved["state"][key]), key
            np.testing.assert_array_equal(prep[0].mean_,saved["mean"])
            np.testing.assert_array_equal(prep[0].scale_,saved["scale"])
            assert prep[1]==saved["target_scale"]
            model.load_state_dict(saved["state"])
            transformed = torch.from_numpy(((sx-saved["mean"].numpy())/saved["scale"].numpy()).astype(np.float32))
            np.testing.assert_array_equal(predict(model,transformed,saved["target_scale"]),pred)
        else:
            torch.save(dict(state=model.state_dict(),mean=torch.from_numpy(prep[0].mean_),
                            scale=torch.from_numpy(prep[0].scale_),target_scale=prep[1],
                            seed=seed,candidate=winner["id"],epochs=stats["stop_epoch"],features=features),model_path)
        runtimes.append(dict(fold=fold,seed=seed,candidate=winner["id"],parameters=winner["parameters"],
                             inference_ms=inference,bytes=model_path.stat().st_size,**stats))
        outer_histories.extend((seed,*row[:2]) for row in history)
    if replay:
        assert winner==archived["winner"]
        assert [t["best_epoch"] for t in chosen[1]]==archived["epochs"]
        np.testing.assert_array_equal(chosen[3],np.load(PRIVATE/f"fold{fold}_inner.npy")[winner["id"]-1])
        np.testing.assert_array_equal(predictions,np.load(PRIVATE/f"fold{fold}_outer.npy"))
        return
    selected_path.write_text(json.dumps(dict(winner=winner,epochs=[t["best_epoch"] for t in chosen[1]]),indent=2))
    np.save(PRIVATE/f"fold{fold}_inner.npy",[r[3] for r in results])
    np.save(PRIVATE/f"fold{fold}_outer.npy",predictions)
    pd.DataFrame([t for r in results for t in r[1]]).to_csv(PRIVATE/f"fold{fold}_trials.csv",index=False)
    pd.DataFrame([dict(rank=i,**r) for i,r in enumerate(ranked,1)]).to_csv(PRIVATE/f"fold{fold}_grid.csv",index=False)
    pd.DataFrame([row for r in results for row in r[2]],columns=["id","seed","epoch","train_scaled_mse","validation_rmse"]).to_csv(PRIVATE/f"fold{fold}_curves.csv",index=False)
    pd.DataFrame(outer_histories,columns=["seed","epoch","train_scaled_mse"]).to_csv(PRIVATE/f"fold{fold}_outer_curves.csv",index=False)
    pd.DataFrame(runtimes).assign(tuning_seconds=tuning_seconds).to_csv(PRIVATE/f"fold{fold}_runtime.csv",index=False)
    frame = pd.DataFrame(dict(Date=score.Date,fold=fold,actual=sy,session_position=score.session_position,
                              ensemble=ensemble(predictions)))
    for seed,pred in zip(protocol["seeds"],predictions,strict=True):
        frame[str(seed)] = pred
    frame.to_csv(PRIVATE/f"fold{fold}_forecasts.csv",index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    assert Path(os.sys.prefix).resolve()==(ROOT/".venv-dl").resolve()
    assert os.sys.version_info[:3]==(3,14,6) and torch.__version__=="2.15.0+cpu"
    subprocess.run(["git","merge-base","--is-ancestor",load_protocol()["reference_commit"],"HEAD"],cwd=ROOT,check=True)
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError("Unexpected development input")
    protocol = load_protocol()
    assert protocol["features"]==FEATURES["X1"]
    configure(protocol)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    MODELS.mkdir(parents=True,exist_ok=True)
    for fold,*partitions in folds(load_matched_data()):
        run_fold(fold,*partitions,protocol,args.replay)
        print(f"Fold {fold} {'replay verified' if args.replay else 'trained and saved'}",flush=True)


if __name__=="__main__":
    main()

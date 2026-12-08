"""D4 eligibility and reference audit. Financial inputs are used only for alignment."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_d1 import read
from run_d3 import digest, ROOT, OUT
from sequence_data import windows, session_ordinals, training_preprocessing
from validate_xgboost_physics import RIDGE
from verify_development import DATA_FILE, EXPECTED, TARGET, load_matched_data, folds

IDS = (1, 2, 4, 6, 10)
D2 = json.loads((OUT/"d2_protocol.json").read_text())
GROUPS = {f"L{i}": D2["features"][f"M{j}"] for i,j in enumerate(IDS,1)}
PRIVATE = OUT/"private/d4"
LENGTHS = (5,20)


def eligible(arrays,sessions,origins):
    built={(g,n):windows(x,sessions,origins,n) for g,x in arrays.items() for n in LENGTHS}
    common=np.logical_and.reduce([reason=="eligible" for _,reason in built.values()])
    return built,common


def references(block):
    manifest=json.loads((OUT/"d3_reproducibility.json").read_text())
    assert digest(OUT/"private/d3/forecasts.csv")==manifest["private_forecast_sha256"]
    assert digest(OUT/"d3_selected.csv")==manifest["aggregate_sha256"]["d3_selected.csv"]
    for path,h in manifest["private_reference_sha256"].items():
        assert digest(ROOT/path)==h
    def align(df):
        df=df.sort_values("Date").reset_index(drop=True)
        np.testing.assert_array_equal(pd.to_datetime(df.Date),block.Date)
        np.testing.assert_array_equal(df.fold,block.fold)
        np.testing.assert_array_equal(df.actual,block.actual)
        if "session_position" in df:
            np.testing.assert_array_equal(df.session_position,block.session_position)
    align(read(OUT/"private/d3/forecasts.csv"))
    mlp=read(OUT/"private/d2/forecasts.csv")
    xgb=read(ROOT/"results/tables/xgboost/physics/predictions.csv")
    ridge=[read(ROOT/f"results/tables/{d}/{n}_walk_forward_predictions.csv") for d,n in
           [("diffusion_combined","diffusion"),("physics_combined","physics")]]
    for i in IDS:
        align(mlp[(mlp.phase=="tuned")&(mlp.model==f"M{i}")])
        align(xgb[xgb.model==f"X{i}"])
        source=next(r for r in ridge if RIDGE[i-1] in set(r.model))
        align(source[source.model==RIDGE[i-1]])


def main():
    protocol=json.loads(Path(__file__).with_name("d4_protocol.json").read_text())
    assert protocol["parent"]==subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    assert digest(DATA_FILE)==EXPECTED==protocol["dataset_sha256"]
    assert GROUPS==protocol["features"]
    for name,expected in protocol["hashes"].items():
        if Path(name).name not in ("d4_eligibility.csv","maps.npz"):
            assert digest(ROOT/name)==expected,name
    raw=pd.read_csv(DATA_FILE,parse_dates=["Date"])
    matched=load_matched_data()
    sessions=session_ordinals(raw.Date)
    np.testing.assert_array_equal(sessions,np.arange(len(raw)))
    arrays={g:raw[cols].to_numpy() for g,cols in GROUPS.items()}
    rows,maps,blocks=[],{},[]
    for f,train,score,inner,val in folds(matched):
        for a,b in ((train,score),(inner,val)):
            assert b.session_position.iloc[0]-a.session_position.iloc[-1]==6
        blocks.append(score.assign(fold=f).rename(columns={TARGET:"actual"}))
        for part,df in (("inner_train",inner),("inner_validation",val),("outer_train",train),("outer_score",score)):
            origins=df.session_position.to_numpy()
            built,common=eligible(arrays,sessions,origins)
            conventional=None
            for g,x in arrays.items():
                shared=[]
                for n in LENGTHS:
                    idx,why=built[g,n]
                    shared.append(idx[common])
                    maps[f"{f}_{part}_{g}_{n}"]=idx[common]
                    rows.append(dict(fold=f,partition=part,group=g,length=n,original=len(df),
                        eligible=int(sum(why=="eligible")),common=int(sum(common)),
                        history=int(sum(why=="history")),session_gap=int(sum(why=="session_gap")),
                        nonfinite=int(sum(why=="nonfinite")),eligible_context=len(np.unique(idx[why=="eligible"])),
                        common_context=len(np.unique(idx[common]))))
                if part.endswith("train"):
                    scaler,target=training_preprocessing(x,shared,df[TARGET].to_numpy()[common])
                    if conventional is None:
                        conventional=scaler
                    np.testing.assert_allclose(scaler.mean_[:8],conventional.mean_,rtol=1e-13,atol=1e-15)
                    np.testing.assert_allclose(scaler.scale_[:8],conventional.scale_,rtol=1e-13,atol=1e-15)
                    assert target==np.mean(df[TARGET].to_numpy()[common])
    references(pd.concat(blocks,ignore_index=True))
    subprocess.run(["git","check-ignore","-q",str((PRIVATE/"maps.npz").relative_to(ROOT))],check=True)
    PRIVATE.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(PRIVATE/"maps.npz",**maps)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"d4_eligibility.csv",index=False)
    assert len(table)==160
    for name in ("results/tables/deep_learning/d4_eligibility.csv","results/tables/deep_learning/private/d4/maps.npz"):
        assert digest(ROOT/name)==protocol["hashes"][name]
    print(table[["fold","partition","original","common"]].drop_duplicates().to_string(index=False))


if __name__=="__main__":
    main()

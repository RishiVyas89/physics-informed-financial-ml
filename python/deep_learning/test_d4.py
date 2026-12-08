"""D4-specific synthetic checks; no development observations are loaded."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import lstm
import run_d3
from lstm_d4 import build,candidate,controlled,fit,tensor
from mlp import configure,predict
from sequence_data import training_preprocessing
from verify_d4_design import eligible,GROUPS,IDS,D2,PRIVATE,ROOT
from validate_xgboost_physics import dm_test,block_means,holm


def suite():
    p=json.loads(Path(__file__).with_name("d4_protocol.json").read_text())
    policy=p["shared_d3_policy"]
    configure(policy)
    assert torch.__version__=="2.15.0+cpu" and not torch.cuda.is_available()
    assert p["features"]==GROUPS and [GROUPS[g] for g in GROUPS]==[D2["features"][f"M{i}"] for i in IDS]
    rng=np.random.default_rng(42)
    full=rng.normal(size=(100,24))
    names=GROUPS["L5"]
    full[18,names.index("pe_r_252_m3")]=np.nan
    arrays={g:full[:,[names.index(col) for col in cols]] for g,cols in GROUPS.items()}
    origins=np.arange(21,80)
    built,common=eligible(arrays,np.arange(100),origins)
    assert np.array_equal(origins[common],np.arange(38,80))
    assert built["L2",20][1][0]=="eligible" and built["L3",20][1][0]=="nonfinite"
    maps=[built["L5",n][0][common] for n in (5,20)]
    for m in maps:
        assert (m[:,-1]==origins[common]).all() and (np.diff(m,axis=1)==1).all()
    target=rng.uniform(.5,1.5,100)
    y=target[origins[common]]
    assert maps[1][0,0]==19 and 19 not in origins
    altered=full.copy()
    altered[80:]*=100
    altered_target=target.copy()
    altered_target[:38]=120
    prep=training_preprocessing(full,maps,y)
    other=training_preprocessing(altered,maps,altered_target[origins[common]])
    np.testing.assert_array_equal(other[0].mean_,prep[0].mean_)
    assert prep[1]==other[1]
    np.testing.assert_allclose(prep[0].mean_,full[19:80].mean(axis=0),atol=1e-14)
    fingerprints=hashlib.sha256()
    for g,x in arrays.items():
        d=x.shape[1]
        scaler,scale=training_preprocessing(x,maps,y)
        np.testing.assert_allclose(scaler.scale_[:8],prep[0].scale_[:8],atol=1e-14)
        for h in (8,16):
            c=candidate(dict(length=20,hidden=h,id=13,lr=.001,weight_decay=.01),d)
            assert sum(t.numel() for t in build(c).parameters())==c["parameters"]
        budgets=dict(zip(policy["seeds"],[2,3,4,5,6],strict=True))
        cc,epochs=controlled(c,d,budgets,policy["seeds"])
        model,hist,best,steps=fit(x[maps[1]],y,(scaler,scale),cc,42,policy,epochs=epochs[42])
        assert best==steps==len(hist)==2
        torch.manual_seed(42)
        initial=build(cc)
        assert any(not torch.equal(t,initial.state_dict()[n]) for n,t in model.state_dict().items())
        v=tensor(scaler,x[maps[1]][:3])
        pred=predict(model,v,scale)
        assert np.isfinite(pred).all()
        if d==8:
            control=lstm.fit(x[maps[1]],y,(scaler,scale),cc,42,policy,epochs=2)[0]
            np.testing.assert_array_equal(pred,predict(control,v,scale))
        k=f"{g}/controlled/1/13/42"
        with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp, patch.object(run_d3,"DB",Path(tmp)/"synthetic.sqlite3"):
            db=run_d3.open_db("synthetic-D4",True)
            run_d3.store(db,k,dict(key=k,weights=model.state_dict()))
            db.close()
            db=run_d3.open_db("synthetic-D4",False)
            initial.load_state_dict(run_d3.load(db,k)["weights"])
            np.testing.assert_array_equal(pred,predict(initial,v,scale))
            db.close()
        fingerprints.update(pred.tobytes())
    d=rng.normal(size=40)
    pos=np.arange(40);pos[20:]+=2
    assert np.isfinite(dm_test(d,4,pos)).all() and block_means(d[:,None],pos>25,5,pos).shape==(5000,1)
    assert np.allclose(holm([.01,.5]),[.02,.5])
    return fingerprints.hexdigest()


if __name__=="__main__":
    if "--child" in sys.argv:
        print(suite())
    else:
        subprocess.run(["git","check-ignore","-q",str((PRIVATE/"synthetic.sqlite3").relative_to(ROOT))],check=True)
        PRIVATE.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(Path(__file__).resolve()),"--child"]
        a,b=[subprocess.check_output(cmd,text=True).strip() for _ in range(2)]
        assert a==b
        print("Fresh-process synthetic replay passed:",a)

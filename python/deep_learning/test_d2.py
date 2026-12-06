"""Synthetic dimension, inheritance, isolation and restart checks."""
import json
import tempfile
from pathlib import Path
import numpy as np

from mlp import build, configure, preprocess
from run_d2 import COUNTS, FROZEN, grids, inherited, cached, database, execute, same
from run_d1 import OUT, load_protocol

p=load_protocol()
configure(p)
rng=np.random.default_rng(42)
features=json.loads(FROZEN.read_text())["features"]
assert tuple(map(len,features.values()))==COUNTS and features["M1"]==p["features"]
archive=json.loads((OUT/"private/d1/fold1_selected.json").read_text())
for cols in features.values():
    assert cols[:8]==features["M1"] and len(set(cols))==len(cols)
    grid=grids(cols,p)
    for candidate in grid:
        build(len(cols),candidate)
    selected,epochs=inherited(grid,archive,p)
    assert epochs==dict(zip(p["seeds"],archive["epochs"]))
    x=rng.normal(size=(66,len(cols)))
    y=rng.uniform(.01,.04,size=66)
    x_val=rng.normal(size=(12,len(cols)))
    y_val=rng.uniform(.01,.04,size=12)
    prep=preprocess(x,y)
    np.testing.assert_allclose(prep[0].mean_,x.mean(axis=0))
    assert prep[1]==y.mean()
    a=execute(x,y,prep,selected,42,p,(x_val,y_val),epochs=2)
    b=execute(x,y,prep,selected,42,p,(x_val,y_val+100),epochs=2)
    same(a,b)
    c=execute(x,y,prep,selected,42,p,(x_val+100,y_val),epochs=2)
    same(dict(a,prediction=c["prediction"]),c)
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"fits.sqlite"
        conn=database(path,"frozen")
        key=("controlled","M2",1,1,42)
        same(a,cached(conn,key,lambda:a))
        conn.close()
        conn=database(path,"frozen")
        same(a,cached(conn,key))
        assert conn.execute("SELECT COUNT(*) FROM fits").fetchone()[0]==1
        conn.close()
        try:
            database(path,"changed")
        except ValueError:
            pass
        else:
            raise AssertionError("Fingerprint mismatch accepted")
print("D2 synthetic dimensionality, scaling, inheritance, scoring isolation and durable resume checks passed")

"""Synthetic D4 CPU measurements, with D3 loop and no financial input."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_d3 import peak_mib
from lstm_d4 import candidate,fit
from mlp import configure,preprocess
from run_d1 import OUT

if __name__=="__main__":
    p=json.loads(Path(__file__).with_name("d3_protocol.json").read_text())
    configure(p)
    rng=np.random.default_rng(42)
    rows=[]
    for n in (1213,2226):
        for d in (12,16,24):
            raw=rng.normal(size=(n+252+19,d))
            y=1+.1*raw[19:,0]
            for length in (5,20):
                ix=np.arange(19,len(raw))[:,None]+np.arange(1-length,1)
                x=raw[ix]
                prep=preprocess(raw[:n+19],y[:n])
                for h in (8,16):
                    c=candidate(dict(length=length,hidden=h,lr=.001,weight_decay=.0001),d)
                    times=[]
                    fit(x[:n],y[:n],prep,c,42,dict(p,epochs_max=4),validation=(x[n:],y[n:]),epoch_times=times)
                    rows.append(dict(n=n,width=d,length=length,hidden=h,warmup=times[0],
                        epoch1=times[1],epoch2=times[2],epoch3=times[3],median=np.median(times[1:]),
                        peak_MiB=peak_mib()))
    pd.DataFrame(rows).to_csv(OUT/"d4_synthetic_benchmark.csv",index=False)

"""Time three synthetic training epochs following one warm-up per cell."""
import ctypes
from ctypes import wintypes
import numpy as np
import pandas as pd
import torch
from run_d1 import load_protocol, OUT
from mlp import configure, preprocess
from lstm import fit


def peak_mib():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak","working","pp","p","np","n","page","peakpage")]
    counters = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1),
                                                    ctypes.byref(counters), ctypes.sizeof(counters)):
        raise OSError("Cannot measure working set")
    return counters.peak / 2**20


if __name__ == "__main__":
    p = load_protocol()
    configure(p)
    rng = np.random.default_rng(42)
    rows = []
    for n in (1232, 2245):
        for length in (5,20):
            x = rng.normal(size=(n+252,length,8))
            y = 1 + .1*x[:,-1,0]
            prep = preprocess(x[:n].reshape(-1,8),y[:n])
            for h in (8,16):
                for control in (False, True):
                    times = []
                    c = dict(length=length, hidden=h, lr=.001, weight_decay=.0001)
                    fit(x[:n],y[:n],prep,c,42,dict(p,epochs_max=4),validation=(x[n:],y[n:]),
                        control=control,epoch_times=times)
                    assert len(times)==4
                    rows.append(dict(n=n,length=length,hidden=h,control=control,
                        warmup=times[0],epoch1=times[1],epoch2=times[2],epoch3=times[3],
                        median=np.median(times[1:]),peak_process_MiB=peak_mib()))
    pd.DataFrame(rows).to_csv(OUT/"d3_synthetic_benchmark.csv", index=False)

"""Width adapters for the frozen D3 training loop; no financial entry point."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn
import lstm


class Recurrent(lstm.Recurrent):
    def __init__(self,width,hidden):
        nn.Module.__init__(self)
        self.layer=nn.LSTM(width,hidden,batch_first=True)
        self.head=nn.Linear(hidden,1)


def build(candidate,control=False):
    if control:
        raise ValueError("D4 uses recurrent models under both policies")
    return Recurrent(candidate["width"],candidate["hidden"])


def tensor(scaler,x):
    if x.ndim!=3 or x.shape[2]!=scaler.n_features_in_:
        raise ValueError("Window width must match the training scaler")
    return torch.from_numpy(scaler.transform(x.reshape(-1,x.shape[2])).reshape(x.shape).astype(np.float32))


# Give D3's fit function its own module namespace. Only the two fixed-width
# factories change; ordinary D3 imports retain their original behavior.
_spec=importlib.util.spec_from_file_location("_d4_training_loop",Path(lstm.__file__))
_loop=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_loop)
_loop.build=build
_loop.tensor=tensor
fit=_loop.fit


def candidate(base,width):
    h=base["hidden"]
    return dict(base,width=width,parameters=4*h*(width+h+2)+h+1)


def controlled(base,width,seed_epochs,seeds):
    if set(seed_epochs)!=set(seeds) or any(not 1<=e<=200 for e in seed_epochs.values()):
        raise ValueError("Incomplete baseline epoch budgets")
    return candidate(base,width),dict(seed_epochs)

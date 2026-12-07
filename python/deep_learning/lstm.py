"""Deterministic sequence regressors. Inputs are CPU tensors [sample,time,feature]."""
import random
from time import perf_counter
import numpy as np
import torch
from torch import nn
from mlp import EarlyStop, predict, rmse

CONTROL_WIDTH = {(5,8):14, (5,16):40, (20,8):4, (20,16):10}


class Recurrent(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.layer = nn.LSTM(8, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (last, _) = self.layer(x)
        return self.head(last[-1])


def build(candidate, control=False):
    length, hidden = candidate["length"], candidate["hidden"]
    if control:
        width = CONTROL_WIDTH[length, hidden]
        return nn.Sequential(nn.Flatten(), nn.Linear(8*length, width), nn.ReLU(), nn.Linear(width, 1))
    return Recurrent(hidden)


def tensor(scaler, x):
    if x.ndim != 3 or x.shape[2] != 8:
        raise ValueError("Expected ordered eight-feature windows")
    z = scaler.transform(x.reshape(-1, 8)).reshape(x.shape)
    return torch.from_numpy(z.astype(np.float32))


def fit(x, y, prep, candidate, seed, policy, *, validation=None, epochs=None, control=False, epoch_times=None):
    if (validation is None) == (epochs is None) or x.shape[1] != candidate["length"]:
        raise ValueError("Expected one stopping policy and the candidate sequence length")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = build(candidate, control).cpu().float()
    scaler, scale = prep
    train = tensor(scaler, x)
    target = torch.tensor(y/scale, dtype=torch.float32)
    options = {k:v for k,v in policy["optimizer"].items() if k not in ("name","decay_bias")}
    opt = torch.optim.AdamW(model.parameters(), lr=candidate["lr"], weight_decay=candidate["weight_decay"], **options)
    stop = EarlyStop()
    if validation is not None:
        vx, vy = validation
        val = tensor(scaler, vx)
        epochs = policy["epochs_max"]
    history = []
    steps = 0
    for epoch in range(1, epochs+1):
        start = perf_counter()
        total = 0.
        model.train()
        for ix in torch.randperm(len(y), generator=generator).split(policy["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = (model(train[ix]).flatten()-target[ix]).square().mean()
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite gradient")
            opt.step()
            steps += 1
            total += loss.item()*len(ix)
        score = None if validation is None else rmse(vy, predict(model, val, scale))
        if not np.isfinite(total) or (score is not None and not np.isfinite(score)):
            raise FloatingPointError("Nonfinite epoch")
        history.append((epoch,total/len(y),score))
        if epoch_times is not None:
            epoch_times.append(perf_counter()-start)
        if validation is not None:
            stop.update(epoch, score, model)
            if epoch-stop.epoch >= policy["patience"]:
                break
    if validation is not None:
        model.load_state_dict(stop.weights)
    return model, history, stop.epoch or epoch, steps

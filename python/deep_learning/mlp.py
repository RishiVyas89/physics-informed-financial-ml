"""Deterministic dense regression shared by nested walk-forward experiments."""
import copy
import random
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def configure(protocol):
    torch.set_num_threads(protocol["threads"])
    torch.set_num_interop_threads(protocol["interop_threads"])
    torch.use_deterministic_algorithms(protocol["deterministic_algorithms"])


def preprocess(x, y):
    scale = np.mean(y, dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training target scale")
    return StandardScaler().fit(x), float(scale)


def build(width, candidate):
    layers = []
    for hidden in candidate["hidden"]:
        layers.extend([nn.Linear(width, hidden), nn.ReLU()])
        if candidate["dropout"]:
            layers.append(nn.Dropout(candidate["dropout"]))
        width = hidden
    layers.append(nn.Linear(width, 1))
    model = nn.Sequential(*layers).float()
    assert sum(p.numel() for p in model.parameters()) == candidate["parameters"]
    return model


def tensor(scaler, x):
    return torch.from_numpy(scaler.transform(x).astype(np.float32))


@torch.inference_mode()
def predict(model, x, scale):
    model.eval()
    return model(x).flatten().numpy().astype(np.float64) * scale


def rmse(y, pred):
    return float(np.sqrt(np.mean(np.square(y - pred))))


class EarlyStop:
    def __init__(self):
        self.score = np.inf
        self.epoch = 0
        self.weights = None

    def update(self, epoch, score, model):
        if score < self.score:
            self.score, self.epoch = score, epoch
            self.weights = copy.deepcopy(model.state_dict())


def fit(x, y, prep, candidate, seed, protocol, *, validation=None, epochs=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed)
    scaler, scale = prep
    train = tensor(scaler, x)
    target = torch.from_numpy((y / scale).astype(np.float32))
    model = build(train.shape[1], candidate)
    options = {k:v for k,v in protocol["optimizer"].items() if k not in {"name","decay_bias"}}
    optimizer = torch.optim.AdamW(model.parameters(), lr=candidate["lr"],
                                  weight_decay=candidate["weight_decay"], **options)
    history = []
    stop = EarlyStop()
    steps = 0
    start = time.perf_counter()
    if validation is not None:
        vx, vy = validation
        val = tensor(scaler, vx)
        epochs = protocol["epochs_max"]
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in torch.randperm(len(train), generator=batches).split(protocol["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            error = (model(train[idx]).flatten() - target[idx]).square().mean()
            error.backward()
            optimizer.step()
            losses.append(error.detach() * len(idx))
            steps += 1
        mse = torch.stack(losses).sum().item() / len(train)
        score = rmse(vy, predict(model, val, scale)) if validation is not None else None
        if not np.isfinite(mse) or (score is not None and not np.isfinite(score)):
            raise ValueError("Nonfinite epoch metric")
        history.append((epoch, mse, score))
        if validation is not None:
            stop.update(epoch, score, model)
            if epoch - stop.epoch >= protocol["patience"]:
                break
    if validation is not None:
        model.load_state_dict(stop.weights)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model, history, dict(best_epoch=stop.epoch or epoch, stop_epoch=epoch,
        best_rmse=stop.score if validation is not None else None, steps=steps,
        seconds=time.perf_counter()-start, finite=True)


def ensemble(predictions):
    return np.mean(predictions, axis=0, dtype=np.float64)


def rank(records):
    return sorted(records, key=lambda r: (r["ensemble_rmse"], r["parameters"], r["id"]))

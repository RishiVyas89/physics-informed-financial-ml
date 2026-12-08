"""Snapshot D5 hypotheses. Inputs to the structural branch are in raw return units."""
import math

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn
from torch.nn import functional as F

FEATURES = ("r", "r_lag1", "r_lag2", "abs_r", "RV5_past", "RV22_past", "sigma20", "M10")
BOUND = math.log(2)
EPS = 1e-8


def variances(x):
    return np.column_stack((x[:, 0] ** 2, x[:, 4] ** 2 / 5, x[:, 5] ** 2 / 22))


def design(x, scale):
    return np.column_stack((np.ones(len(x)), 5 * variances(x) / scale**2))


def fit_baseline(x, y):
    scale = np.mean(y, dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0 or np.any(y < 0):
        raise ValueError("Invalid training target")
    coefficients, _ = nnls(design(x, scale), (y / scale)**2 - EPS**2)
    return scale, coefficients


def baseline(x, scale, coefficients):
    return scale * np.sqrt(EPS**2 + design(x, scale) @ coefficients)


class Forecaster(nn.Module):
    """Return scaled volatility and dimensionless log correction."""
    def __init__(self, hybrid):
        super().__init__()
        self.hybrid = hybrid
        self.hidden = nn.Linear(8, 8)
        self.output = nn.Linear(8, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.constant_(self.output.bias, 0 if hybrid else math.log(math.expm1(1)))

    def forward(self, x, scaled_base=None):
        raw = self.output(F.relu(self.hidden(x))).flatten()
        if self.hybrid:
            correction = BOUND * torch.tanh(raw)
            return scaled_base * correction.exp(), correction
        return F.softplus(raw) + EPS, torch.zeros_like(raw)


def objective(model, forecast, target, correction, strength):
    penalty = correction.square().mean() if model.hybrid else torch.cat(
        [layer.weight.flatten() for layer in (model.hidden, model.output)]).square().mean()
    return F.mse_loss(forecast, target) + strength * penalty

"""F4 GARCH-X with physics features, as frozen in docs/finance/F4_design.md (revision 3).

    sigma2[t] = omega * exp(delta' z[t]) + alpha * x[t-1]^2 + beta * sigma2[t-1]      (x = 100 r, zero mean)

z[t] is the standardised regressor *for* session t (known at the end of t-1; the alignment of snapshot
columns to variance dates is done by the caller, design section 3.2). With no regressor (k = 0) the code path
is Gaussian GARCH(1,1) (B4) with arch's start value, bounds and linear constraint.

No market data is read by this module.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal

import garch_core as gc

UNIT = 100.0
HORIZON = 5
DELTA_BOUND = 3.0
BOUND_TOL = 1e-4                      # CL-10 tolerance, reused for delta
PERSIST_TOL = 1e-6
NESTED_TOL = 1e-6                     # GX loglik may not fall below B4's by more than this
FTOL, MAXITER = 1e-12, 2000
RETRY = [(0.05, 0.90), (0.10, 0.80)]  # S2, S3 (protocol retry starts)
EXP_ARG_MAX = 50.0
S2_MIN, S2_MAX = 1e-12, 1e8           # percent^2
SCALE_MIN = 1e-8
SIM_SEED, SIM_PATHS = 20261211, 10_000
MODEL_INDEX = {"B4_GARCH11_N": 5, "GX-H": 11, "GX-PE": 12, "GX-D": 13, "GX-RV": 14, "GX-ALL": 15,
               "GX-ALL-noH": 16, "GX-ALL-noPE": 17, "GX-ALL-noD": 18}


# ------------------------------------------------------------------ core recursion
def start_value(omega, alpha, beta, bc):
    """B4 start rule (arch convention); no regressor needed before the first session."""
    return omega + (alpha + beta) * bc


def variance(x, Z, omega, alpha, beta, delta, s0):
    """sigma2[0] = s0; sigma2[t] = omega e^{delta'Z[t]} + alpha x[t-1]^2 + beta sigma2[t-1].
    x: (n,), Z: (n, k). Linear filter, identical to the explicit loop up to rounding."""
    x = np.asarray(x, float)
    n = x.size
    e = x[:-1]
    c = omega * np.exp(Z[1:] @ delta) + alpha * e * e if Z.shape[1] else omega + alpha * e * e   # loop's operation order
    s2 = np.empty(n)
    s2[0] = s0
    if n > 1:
        s2[1:], _ = signal.lfilter([1.0], [1.0, -beta], c, zi=[beta * s0])
    return s2


def variance_loop(x, Z, omega, alpha, beta, delta, s0):
    """Explicit loop, kept as the readable reference for the tests."""
    s2 = np.empty(len(x))
    s2[0] = s0
    for t in range(1, len(x)):
        s2[t] = omega * np.exp(float(Z[t] @ delta)) + alpha * x[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def nll_terms(x, s2):
    return 0.5 * (np.log(2 * np.pi) + np.log(s2) + x * x / s2)


# ------------------------------------------------------------------ standardisation
def standardise(raw, train_index):
    """Moments from the training entries only (ddof = 0); returns (z, mean, sd). raw: (n,) or (n, k)."""
    raw = np.asarray(raw, float)
    raw2 = raw.reshape(len(raw), -1)
    m = raw2[train_index].mean(axis=0)
    s = raw2[train_index].std(axis=0)
    if np.any(~np.isfinite(s)) or np.any(s <= SCALE_MIN):
        raise FloatingPointError("degenerate regressor: training standard deviation <= 1e-8")
    return (raw2 - m) / s, m, s


# ------------------------------------------------------------------ fitting
@dataclass
class GXFit:
    name: str
    k: int
    status: str = "failed"
    omega: float = np.nan
    alpha: float = np.nan
    beta: float = np.nan
    delta: np.ndarray = field(default_factory=lambda: np.zeros(0))
    backcast: float = np.nan
    sigma2_0: float = np.nan
    loglik: float = np.nan
    nobs: int = 0
    attempts: list = field(default_factory=list)
    delta_at_bound: list = field(default_factory=list)
    persistence_at_bound: bool = False
    se: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)

    @property
    def theta(self):
        return np.r_[self.omega, self.alpha, self.beta, self.delta]

    def summary(self):
        return {"name": self.name, "status": self.status, "k": self.k, "omega": self.omega, "alpha": self.alpha,
                "beta": self.beta, "delta": list(map(float, self.delta)), "loglik": self.loglik, "nobs": self.nobs,
                "sigma2_0": self.sigma2_0, "backcast": self.backcast, "attempts": self.attempts,
                "delta_at_bound": self.delta_at_bound, "persistence_at_bound": self.persistence_at_bound,
                "robust_se": self.se, "checks": self.checks}


def bounds_for(x, k):
    v = float(np.mean(x * x))
    return [(1e-8 * v, 10.0 * v), (0.0, 1.0), (0.0, 1.0)] + [(-DELTA_BOUND, DELTA_BOUND)] * k


def _objective(x, Z, bc):
    k = Z.shape[1]

    def f(theta):
        w, a, b = theta[:3]
        d = theta[3:3 + k]
        s2 = variance(x, Z, w, a, b, d, start_value(w, a, b, bc))
        if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
            return 1e10
        return float(np.mean(nll_terms(x, s2)))
    return f


def numeric_checks(x, Z, theta, bc):
    """Overflow/underflow guards of design section 8 on a fitted or filtered path. Returns dict of booleans."""
    w, a, b = theta[:3]
    d = np.asarray(theta[3:], float)
    arg = Z @ d if Z.shape[1] else np.zeros(len(x))
    s2 = variance(x, Z, w, a, b, d, start_value(w, a, b, bc))
    return {"exp_argument_below_50": bool(np.all(np.abs(arg) < EXP_ARG_MAX)),
            "sigma2_finite": bool(np.all(np.isfinite(s2))),
            "sigma2_in_range": bool(np.all((s2 > S2_MIN) & (s2 < S2_MAX))),
            "max_abs_exp_argument": float(np.max(np.abs(arg))) if arg.size else 0.0,
            "min_sigma2": float(np.min(s2)), "max_sigma2": float(np.max(s2))}


def fit_gx(name, x, Z, s1=None, b4_loglik=None, starts=None):
    """Gaussian QMLE of GARCH-X on the estimation window x (percent returns), Z aligned (n, k), standardised.

    s1: (omega, alpha, beta) of the archived B4 fit for this window (start S1, delta = 0).
    b4_loglik: archived B4 log-likelihood for the nested-optimum check (None skips it, e.g. for B4 itself).
    starts: optional explicit list of start vectors (used for the arch-start B4 reproduction check).
    """
    x = np.asarray(x, float)
    Z = np.asarray(Z, float).reshape(len(x), -1)
    k = Z.shape[1]
    bc = gc.backcast(x)
    v = float(np.mean(x * x))
    fit = GXFit(name=name, k=k, backcast=bc, nobs=x.size)
    if starts is None:
        starts = ([np.r_[s1, np.zeros(k)]] if s1 is not None else []) + \
                 [np.r_[v * (1 - a - b), a, b, np.zeros(k)] for a, b in RETRY]
    f = _objective(x, Z, bc)
    cons = [{"type": "ineq", "fun": lambda th: 1.0 - th[1] - th[2]}]
    bnds = bounds_for(x, k)
    for i, th0 in enumerate(starts, 1):
        rec = {"start": f"S{i}" if len(starts) == 3 or s1 is not None else f"explicit{i}"}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = optimize.minimize(f, np.asarray(th0, float), method="SLSQP", bounds=bnds, constraints=cons,
                                        options={"ftol": FTOL, "maxiter": MAXITER})
        except Exception as exc:                        # numerical failure counts as a failed start
            rec.update(success=False, reason=repr(exc))
            fit.attempts.append(rec)
            continue
        th = res.x
        ll = -float(res.fun) * x.size
        reason = None
        if not res.success:
            reason = f"SLSQP: {res.message}"
        elif not (np.all(np.isfinite(th)) and np.isfinite(ll)) or res.fun >= 1e10:
            reason = "non-finite parameters, variance or objective"
        elif b4_loglik is not None and ll < b4_loglik - NESTED_TOL:
            reason = f"nested-optimum check: loglik {ll:.8f} < B4 {b4_loglik:.8f}"
        chk = numeric_checks(x, Z, th, bc) if reason is None else {}
        if reason is None and not (chk["exp_argument_below_50"] and chk["sigma2_finite"] and chk["sigma2_in_range"]):
            reason = "overflow/underflow check failed"
        rec.update(success=reason is None, reason=reason, nit=int(res.get("nit", -1)), loglik=ll)
        fit.attempts.append(rec)
        if reason is None:
            fit.status = "ok"
            fit.omega, fit.alpha, fit.beta = map(float, th[:3])
            fit.delta = np.asarray(th[3:], float)
            fit.loglik = ll
            fit.sigma2_0 = start_value(fit.omega, fit.alpha, fit.beta, bc)
            fit.delta_at_bound = [bool(abs(d) >= DELTA_BOUND - BOUND_TOL) for d in fit.delta]
            fit.persistence_at_bound = bool(fit.alpha + fit.beta >= 1 - PERSIST_TOL)
            fit.checks = {"training": chk}
            fit.se = sandwich_se(x, Z, fit)
            return fit
    return fit


def loglik_at(x, Z, theta):
    x = np.asarray(x, float)
    Z = np.asarray(Z, float).reshape(len(x), -1)
    bc = gc.backcast(x)
    w, a, b = theta[:3]
    s2 = variance(x, Z, w, a, b, np.asarray(theta[3:], float), start_value(w, a, b, bc))
    return -float(np.sum(nll_terms(x, s2)))


def sandwich_se(x, Z, fit, rel=1e-4):
    """Sandwich standard errors: numerical Hessian (central differences) and OPG of per-observation scores.
    Parameters at a bound get an undefined (None) standard error."""
    bc = fit.backcast
    th = fit.theta
    p = th.size

    def terms(t):
        w, a, b = t[:3]
        s2 = variance(x, Z, w, a, b, t[3:], start_value(w, a, b, bc))
        return nll_terms(x, s2)

    h = rel * np.maximum(np.abs(th), 1e-3)
    J = np.empty((x.size, p))
    for i in range(p):
        e = np.zeros(p); e[i] = h[i]
        J[:, i] = (terms(th + e) - terms(th - e)) / (2 * h[i])
    H = np.empty((p, p))
    for i in range(p):
        for j in range(i, p):
            ei = np.zeros(p); ei[i] = h[i]
            ej = np.zeros(p); ej[j] = h[j]
            val = (terms(th + ei + ej).sum() - terms(th + ei - ej).sum()
                   - terms(th - ei + ej).sum() + terms(th - ei - ej).sum()) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = val
    names = ["omega", "alpha", "beta"] + [f"delta{j + 1}" for j in range(fit.k)]
    lo = np.array([b[0] for b in bounds_for(x, fit.k)])
    hi = np.array([b[1] for b in bounds_for(x, fit.k)])
    at_bound = (th - lo <= BOUND_TOL * np.maximum(1, np.abs(lo))) | (hi - th <= BOUND_TOL * np.maximum(1, np.abs(hi)))
    try:
        Hi = np.linalg.inv(H)
        V = Hi @ (J.T @ J) @ Hi
        se = np.sqrt(np.clip(np.diag(V), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    return {n: (None if at_bound[i] or not np.isfinite(se[i]) else float(se[i])) for i, n in enumerate(names)}


# ------------------------------------------------------------------ filtering and forecasting
def forecast(fit, x_path, Z_path, origin_idx, policy="freeze"):
    """Forecasts with frozen parameters.

    x_path: percent returns from the first session of the estimation window through the last origin.
    Z_path: standardised regressors for variance dates first .. last origin + 1 (one more row than x_path).
    origin_idx: indices into x_path of the forecast origins (all after the estimation window).
    policy: "freeze" (z_{t+h} := z_{t+1}) or "revert" (z_{t+h} := 0 for h >= 2).
    Returns var_path (n x 5, percent^2), sigma2_next and the frozen intercepts c (percent^2).
    """
    x_path = np.asarray(x_path, float)
    Z_path = np.asarray(Z_path, float).reshape(len(x_path) + 1, -1)
    w, a, b, d = fit.omega, fit.alpha, fit.beta, fit.delta
    s2 = variance(x_path, Z_path[:-1], w, a, b, d, fit.sigma2_0)
    origin_idx = np.asarray(origin_idx, int)
    arg_next = Z_path[origin_idx + 1] @ d if fit.k else np.zeros(origin_idx.size)
    c_next = w * np.exp(arg_next)
    e = x_path[origin_idx]
    nxt = c_next + a * e * e + b * s2[origin_idx]                  # f2_models.filter_variance order
    c_h = c_next if policy == "freeze" else np.full(origin_idx.size, w)
    path = np.empty((origin_idx.size, HORIZON))
    path[:, 0] = nxt
    for h in range(1, HORIZON):
        path[:, h] = c_h + (a + b) * path[:, h - 1]
    arg_all = Z_path @ d if fit.k else np.zeros(len(Z_path))
    checks = {"exp_argument_below_50": bool(np.all(np.abs(arg_all) < EXP_ARG_MAX)),
              "sigma2_finite_in_range": bool(np.all(np.isfinite(s2)) and np.all((s2 > S2_MIN) & (s2 < S2_MAX))),
              "path_finite_positive": bool(np.all(np.isfinite(path)) and np.all(path > 0))}
    return {"var_path": path, "sigma2_next": nxt, "c": c_next, "checks": checks}


def rv5(var_path_percent2):
    """Primary mapping sqrt(sum_h E sigma2), decimal units."""
    return np.sqrt(var_path_percent2.sum(axis=1)) / UNIT


def secondary_mapping(fit, sigma2_next, c, fold, model_index, paths=SIM_PATHS):
    """E[sqrt(sum_{h=1..5} r_{t+h}^2) | F_t] by Monte Carlo, Gaussian innovations, regressor frozen (decimal).
    Same operation order as f2_models.secondary_mapping, so delta = 0 reproduces B4 exactly."""
    rng = np.random.RandomState(SIM_SEED + 100 * int(fold) + int(model_index))
    a, b = fit.alpha, fit.beta
    out = np.empty(len(sigma2_next))
    for i, (s0, ci) in enumerate(zip(sigma2_next, c)):
        s = np.full(paths, s0)
        cum = np.zeros(paths)
        for _ in range(HORIZON):
            e2 = s * rng.standard_normal(paths) ** 2
            cum += e2
            s = ci + a * e2 + b * s
        out[i] = np.mean(np.sqrt(cum)) / UNIT
    return out


# ------------------------------------------------------------------ the AR(1) benchmark of design section 4
def ar1_exact_exp_mean(delta, z_next, rho, q, h):
    """E[exp(delta z_{t+h}) | z_{t+1}] for a Gaussian AR(1) z (scalar), h >= 1."""
    m = rho ** (h - 1) * z_next
    var = q * (1 - rho ** (2 * (h - 1))) / (1 - rho ** 2)
    return np.exp(delta * m + 0.5 * delta ** 2 * var)

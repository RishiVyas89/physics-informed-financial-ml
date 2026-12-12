"""F3 advanced volatility models, as specified in python/finance/f_protocol_v1.0.json.

Models (protocol `candidate_models.F3_advanced`; model_index by CL-1):
    A1_GARCH11_t       GARCH(1,1), unit-variance Student-t innovations, nu in (2.05, 500)          index 6, k = 4
    A2_GJR111_N        GJR-GARCH(1,1,1), Gaussian QMLE                                             index 7, k = 4
    A3_GJR111_t        GJR-GARCH(1,1,1), Student-t                                                 index 8, k = 5
    A4_EGARCH111_N     EGARCH(1,1,1), Gaussian                                                     index 9, k = 4
    A5_EGARCH111_GED   EGARCH(1,1,1), unit-variance GED, shape nu in [1.05, 500] (D-A5)            index 10, k = 5

Protocol rules implemented here (shared with F2 through f2_models):
* Estimation on 100 r over the training-only window; arch 9.0.0 (quasi-)likelihood with its constants.
* Start value: GARCH/GJR sigma2_0 = omega + (alpha + gamma/2 + beta) backcast; EGARCH ln sigma2_0 = omega_arch +
  beta ln(backcast) (arch's EGARCH convention: no shock terms at t = 0). backcast = 0.94-weighted mean of the first
  75 squared returns of the window.
* Frozen-parameter filtering through every session p <= t (purge sessions included); r[p] for p > t never used.
* Primary mapping sqrt(sum_h E[sigma2_{t+h} | F_t]).
    GARCH/GJR: analytic, sigma2_{t+h} = omega + (alpha + gamma/2 + beta) sigma2_{t+h-1} (symmetric innovations).
    EGARCH: the project's seeded simulator (egarch_sim.py, decision 6): 10,000 paths, RandomState(20261211 +
    100 fold + model_index), origins in chronological order; the same paths give the secondary mapping.
* Secondary mapping (GARCH/GJR): Monte Carlo with the model's own innovation law, same seeding.
* EGARCH centring (CL-6): parameters are reported with |z| centred by E|z| under the innovation law; arch's omega
  (centred by sqrt(2/pi)) is kept as `omega_arch` for the recursion.
* Retries and failures: arch default start; if convergence_flag != 0, (alpha, beta) = (0.05, 0.90) then (0.10, 0.80)
  with gamma = 0, the distribution shape at arch's default start, and omega by variance targeting (EGARCH:
  log-variance targeting omega = (1 - beta) ln mean(x^2)) -- CL-7. Three failed starts -> "failed", no substitution.
* A fitted nu at a bound is flagged (R5); it is not a failure.

No market data is read by this module.
"""
from __future__ import annotations

import warnings

import numpy as np
from arch import arch_model
from arch.univariate.distribution import GeneralizedError

import egarch_sim as es
import f2_models as fm
import garch_core as gc

UNIT, HORIZON = fm.UNIT, fm.HORIZON
SIM_SEED, SIM_PATHS = fm.SIM_SEED, fm.SIM_PATHS
MODEL_INDEX = fm.MODEL_INDEX
A_MODELS = fm.F3_MODELS
GED_NU_BOUNDS = (1.05, 500.0)
T_NU_BOUNDS = (2.05, 500.0)          # arch 9.0.0 default, = protocol
SPEC = {   # model: (vol, o, dist, n_params)
    "A1_GARCH11_t": ("GARCH", 0, "t", 4),
    "A2_GJR111_N": ("GARCH", 1, "normal", 4),
    "A3_GJR111_t": ("GARCH", 1, "t", 5),
    "A4_EGARCH111_N": ("EGARCH", 1, "normal", 4),
    "A5_EGARCH111_GED": ("EGARCH", 1, "ged", 5),
}
SQRT2PI = float(np.sqrt(2 / np.pi))


class GEDBounded(GeneralizedError):
    """arch's GED with the protocol's shape bounds [1.05, 500] (arch's default lower bound is 1.01)."""

    def bounds(self, resids):
        return [GED_NU_BOUNDS]


def is_egarch(model):
    return SPEC[model][0] == "EGARCH"


def dist_of(model):
    return SPEC[model][2]


def n_params(model):
    return SPEC[model][3]


class AFit(fm.Fit):
    """Fit record for A models. params are on the percent scale; EGARCH omega is in the protocol centring."""
    nu_at_bound: bool = False

    def persistence(self):
        p = self.params
        if not p:
            return float("nan")
        if is_egarch(self.model):
            return p["beta"]                                    # persistence of ln sigma2
        return p["alpha"] + 0.5 * p.get("gamma", 0.0) + p["beta"]

    def summary(self):
        s = super().summary()
        if is_egarch(self.model) and self.params:
            # half-life of ln sigma2 shocks; unconditional variance is not a closed form for EGARCH
            s["unconditional_variance_percent2"] = float("nan")
        s["nu_at_bound"] = bool(getattr(self, "nu_at_bound", False))
        s["distribution"] = dist_of(self.model)
        return s


def _model(x, model):
    vol, o, dist, _ = SPEC[model]
    am = arch_model(x, mean="Zero", vol=vol, p=1, o=o, q=1, dist="normal" if dist == "ged" else dist, rescale=False)
    if dist == "ged":
        am.distribution = GEDBounded()
    return am


def _retry_start(am, model, x, a, b):
    var = float(np.mean(x * x))
    vol, o, dist, _ = SPEC[model]
    if vol == "EGARCH":
        head = [(1 - b) * np.log(var), a, 0.0, b]
    else:
        head = [var * (1 - a - b), a] + ([0.0] if o else []) + [b]
    shape = am.distribution.starting_values(x / np.sqrt(var))        # arch's default start for nu (empty if normal)
    return np.r_[head, np.asarray(shape, dtype=float)]


def _names(model):
    vol, o, dist, _ = SPEC[model]
    n = ["omega", "alpha"] + (["gamma"] if o else []) + ["beta"]
    return n + (["nu"] if dist in ("t", "ged") else [])


def _arch_fit(x, model, start, fitter=None):
    am = _model(x, model)
    sv = None if start is None else _retry_start(am, model, x, *start)
    fit = fitter or (lambda m, s: m.fit(starting_values=s, disp="off", options={"maxiter": 1000}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(am, sv)


def arch_params(fit):
    """(omega, alpha, gamma, beta) in arch's own parameterisation (EGARCH omega centred by sqrt(2/pi))."""
    p = fit.params
    g = p.get("gamma", 0.0)
    w = p["omega_arch"] if is_egarch(fit.model) else p["omega"]
    return w, p["alpha"], g, p["beta"]


def start_value(fit_model_name, w, a, g, b, bc):
    if is_egarch(fit_model_name):
        return float(np.exp(w + b * np.log(bc)))
    return gc.arch_start(w, a, g, b, bc)


def variance_series(model, x, w, a, g, b, s0):
    """Conditional variances sigma2[p] for x[first..], arch parameterisation."""
    if is_egarch(model):
        return gc.egarch_variance(x, w, a, g, b, s0, e_abs_z=SQRT2PI)
    return gc.gjr_variance(x, w, a, g, b, s0)


def own_nll(model, x, s2, nu=None):
    """The project's own negative log-likelihood with arch's constants (independent check)."""
    d = dist_of(model)
    if d == "normal":
        return gc.gaussian_nll(x, s2)
    if d == "t":
        return gc.std_t_nll(x, s2, nu)
    return float(-np.sum(es.ged_logpdf(x / np.sqrt(s2), nu) - 0.5 * np.log(s2)))


def fit_model(model, r, est_window, fitter=None):
    """Fit one A model on r[est_window] (decimal returns). Training data only."""
    x = fm._window(r, est_window)
    bc = gc.backcast(x)
    f = AFit(model=model, est_window=tuple(int(v) for v in est_window), status="failed", backcast=bc,
             nobs=x.size, k=n_params(model))
    names = _names(model)
    for start in fm.RETRY_STARTS:
        try:
            res = _arch_fit(x, model, start, fitter)
            flag = int(res.convergence_flag)
            vals = res.params.to_numpy(dtype=float)
            ok = flag == 0 and np.all(np.isfinite(vals)) and np.isfinite(res.loglikelihood)
        except Exception as exc:                                  # numerical failure counts as a failed start
            f.attempts.append({"start": start, "convergence_flag": None, "error": repr(exc)})
            continue
        f.attempts.append({"start": start, "convergence_flag": flag})
        if not ok:
            continue
        p = dict(zip(names, map(float, vals)))
        se = dict(zip(names, map(float, res.std_err.to_numpy(dtype=float))))
        if is_egarch(model):
            nu = p.get("nu")
            p["omega_arch"] = p["omega"]
            p["omega"] = p["omega_arch"] - p["alpha"] * (SQRT2PI - es.e_abs_z(dist_of(model), nu))   # CL-6
            se["omega_arch"] = se["omega"]
        f.params, f.robust_se = p, se
        f.loglik = float(res.loglikelihood)
        w, a, g, b = arch_params(f)
        f.sigma2_0 = start_value(model, w, a, g, b, bc)
        s2 = variance_series(model, x, w, a, g, b, f.sigma2_0)
        f.diagnostics = fm._diagnostics(x, s2)
        f.diagnostics["arch_cond_var_max_rel_gap"] = float(np.max(np.abs(s2 / res.conditional_volatility ** 2 - 1)))
        f.diagnostics["own_loglik_gap"] = float(abs(-own_nll(model, x, s2, p.get("nu")) - f.loglik))
        if "nu" in p:
            lo, hi = GED_NU_BOUNDS if dist_of(model) == "ged" else T_NU_BOUNDS
            f.nu_at_bound = bool(min(abs(p["nu"] - lo), abs(p["nu"] - hi)) < 1e-4 * max(1.0, lo))
            f.boundary = f.nu_at_bound
        f.status = "ok"
        return f
    return f                                                      # "failed": no substitution


# ---------------------------------------------------------------- forecasting
def filter_next(fit, r, last):
    """Frozen-parameter pass over r[first .. last]; returns sigma2_{p+1|p} (percent^2) for every p."""
    first = fit.est_window[0]
    x = UNIT * np.asarray(r[first:last + 1], dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("missing return in the state-update path: abort")
    w, a, g, b = arch_params(fit)
    s2 = variance_series(fit.model, x, w, a, g, b, fit.sigma2_0)
    if is_egarch(fit.model):
        z = x / np.sqrt(s2)
        return np.exp(w + a * (np.abs(z) - SQRT2PI) + g * z + b * np.log(s2))
    return w + (a + g * (x < 0)) * x * x + b * s2


def forecast(fit, r, origins, fold, secondary=True, paths=SIM_PATHS):
    """Forecasts at session positions `origins` (after the estimation window, chronological).

    Returns dict var_path (n x 5, decimal^2), rv5 (primary, decimal) and rv5_secondary; EGARCH also mc_se_sum_var."""
    origins = np.asarray(origins, dtype=int)
    if fit.status != "ok":
        raise RuntimeError(f"{fit.model} failed in this fold: no forecast, no substitution")
    if np.any(origins <= fit.est_window[1]) or np.any(np.diff(origins) <= 0):
        raise ValueError("origins must be increasing and after the estimation window")
    nxt = filter_next(fit, r, int(origins.max()))[origins - fit.est_window[0]]
    rs = es.rng_for(fold, MODEL_INDEX[fit.model])
    dist, nu = dist_of(fit.model), fit.params.get("nu")
    p = fit.params
    out = {}
    if is_egarch(fit.model):
        par = (p["omega"], p["alpha"], p["gamma"], p["beta"])          # protocol centring
        paths_ = [es.forecast_origin(np.log(v), par, dist, rs, nu, paths, HORIZON, centre="model") for v in nxt]
        var_path = np.array([o["var_path"] for o in paths_])
        out["mc_se_sum_var"] = np.array([o["sum_var_se"] for o in paths_]) / UNIT ** 2
        out["rv5_secondary"] = np.array([o["expected_rv"] for o in paths_]) / UNIT
        out["var_path"] = var_path / UNIT ** 2
        out["rv5"] = np.sqrt(var_path.sum(axis=1)) / UNIT
        return out
    w, a, g, b = arch_params(fit)
    phi = a + 0.5 * g + b
    path = np.empty((origins.size, HORIZON))
    path[:, 0] = nxt
    for h in range(1, HORIZON):
        path[:, h] = w + phi * path[:, h - 1]
    out["var_path"] = path / UNIT ** 2
    out["rv5"] = np.sqrt(path.sum(axis=1)) / UNIT
    if secondary:
        sec = np.empty(origins.size)
        for i, s0 in enumerate(nxt):
            z = es.draw(rs, dist, (paths, HORIZON), nu)                 # same (paths, horizon) layout as EGARCH
            s = np.full(paths, s0)
            cum = np.zeros(paths)
            for h in range(HORIZON):
                e = np.sqrt(s) * z[:, h]
                cum += e * e
                s = w + (a + g * (e < 0)) * e * e + b * s
            sec[i] = np.mean(np.sqrt(cum)) / UNIT
        out["rv5_secondary"] = sec
    return out


def egarch_exact_path(fit, lns2_next):
    """Exact E[sigma2_{t+h} | F_t] (percent^2) for EGARCH-N (closed form) and EGARCH-GED (quadrature).
    The shock factors do not depend on the origin, so they are computed once and scaled."""
    p = fit.params
    base = es.exact_var_path(0.0, p["omega"], p["alpha"], p["gamma"], p["beta"], dist_of(fit.model), p.get("nu"))
    expo = p["beta"] ** np.arange(HORIZON)
    return base[None, :] * np.exp(np.outer(lns2_next, expo))


# ---------------------------------------------------------------- selection
def select(inner_qlike, inner_status):
    """Protocol selection (decision 4, R2): lowest inner-validation QLIKE among candidates whose inner fit and
    inner forecasts succeeded; exact ties broken by fewer parameters, then lower ID (A1 < ... < A5).
    Returns the model id, or None if every candidate failed (R2: 'F3 selected' undefined in that fold)."""
    elig = [m for m in A_MODELS if inner_status.get(m) == "ok" and np.isfinite(inner_qlike.get(m, np.nan))]
    if not elig:
        return None
    return min(elig, key=lambda m: (inner_qlike[m], n_params(m), A_MODELS.index(m)))

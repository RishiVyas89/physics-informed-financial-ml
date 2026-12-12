"""F2 conventional volatility models, implemented as specified in python/finance/f_protocol_v1.0.json
(unchanged for F2 from v0.1, python/finance/f_protocol.json).

Models (protocol `candidate_models.F2_conventional`):
    B1_HV22       RV5_hat = sqrt(5/22) * RV22_past, no parameters
    B2_EWMA94     sigma2_t = 0.94 sigma2_{t-1} + 0.06 eps_{t-1}^2 (RiskMetrics), no parameters
    B2b_EWMA_ML   as B2, lambda by training-only Gaussian QMLE on the M window, lambda in [0.80, 0.995] (secondary)
    B3_ARCH1_N    sigma2_t = omega + alpha eps_{t-1}^2, Gaussian QMLE (arch)
    B4_GARCH11_N  sigma2_t = omega + alpha eps_{t-1}^2 + beta sigma2_{t-1}, Gaussian QMLE (arch)

Protocol rules implemented here:
* Units: estimate on x = 100 * r; variance forecasts are divided by 1e4 before use in decimal units.
* Estimation window M: r[p] for P_0 <= p <= P_T + 5. Every return in it must be finite (a missing return aborts).
* Start value: sigma2_0 = omega + (alpha + gamma/2 + beta) * backcast, where backcast = the 0.94-weighted mean
  of the first 75 squared returns of the estimation window (arch convention; EWMA gives sigma2_0 = backcast).
* State updates: with frozen parameters, the recursion runs from the first session of the estimation window
  through every session p <= t using the observed r[p], including purge-gap sessions and sessions outside the
  matched sample. This is filtering, not refitting.
* The forecast at origin t uses r[p], p <= t, only. Realised targets are never an input.
* Primary mapping: RV5_hat(t) = sqrt(sum_{h=1..5} E[sigma2_{t+h} | F_t]) in decimal units.
  Analytic multistep: ARCH/GARCH sigma2_{t+h} = omega + (alpha + beta) sigma2_{t+h-1}; EWMA flat.
* Secondary mapping (reported separately): E[sqrt(sum_{h=1..5} r_{t+h}^2) | F_t] by Monte Carlo, 10,000 paths,
  numpy RandomState(20261211 + 100*fold + model_index).
* Starting values: arch default; if convergence_flag != 0 retry from (alpha, beta) = (0.05, 0.90), then (0.10, 0.80),
  with omega by variance targeting. After three failed starts the model is marked failed for that fold;
  nothing is substituted.

Implementation conventions that the protocol leaves open (documented in docs/finance/F2_preparation_report.md):
* model_index = 1-based position in the protocol's candidate list (B1 = 1 ... B4 = 5, A1 = 6 ... A5 = 10).
* For ARCH(1) the retry starts use alpha = 0.05, then 0.10 (beta does not exist), omega = var * (1 - alpha).
* B1 has no stochastic model, so the secondary mapping is not defined for it (NaN).
* Fold geometry (protocol `folds.reuse_not_reimplement`): the primary path is `audited_fold_plan`, which imports
  the audited `folds` from python/evaluate_xgboost_physics.py unmodified. `fold_plan` is an independent
  re-implementation of the same index arithmetic, kept as a cross-check; `checked_fold_plan` returns the audited
  plan only if the two agree exactly, and raises otherwise (clarification CL-5).

No market data is read by this module.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from arch import arch_model
from arch.univariate import EWMAVariance, ZeroMean
from scipy import optimize
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

import garch_core as gc

UNIT = 100.0                      # estimate on 100 * r
HORIZON = 5
LAMBDA_FIXED = 0.94
LAMBDA_BOUNDS = (0.80, 0.995)
RETRY_STARTS = [None, (0.05, 0.90), (0.10, 0.80)]
F2_MODELS = ("B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N")
F3_MODELS = ("A1_GARCH11_t", "A2_GJR111_N", "A3_GJR111_t", "A4_EGARCH111_N", "A5_EGARCH111_GED")   # A5: GED replaces t (decision D-A5)
MODEL_INDEX = {m: i for i, m in enumerate(F2_MODELS + F3_MODELS, 1)}
SIM_SEED = 20261211
SIM_PATHS = 10_000

# Fold design (protocol `folds`)
N_SPLITS, TEST_SIZE, GAP = 4, 252, 5


# ------------------------------------------------------------------ folds
FOLD_KEYS = ("fold", "P0", "outer_train_rows", "inner_train_rows", "outer_estimation", "inner_estimation",
             "scoring_origins", "validation_origins")


def _plan_entry(k, p0, train_pos, inner_pos, score_pos, val_pos):
    return {"fold": int(k), "P0": int(p0),
            "outer_train_rows": int(len(train_pos)), "inner_train_rows": int(len(inner_pos)),
            "outer_estimation": (int(p0), int(train_pos[-1]) + HORIZON),          # P_T + 5
            "inner_estimation": (int(p0), int(inner_pos[-1]) + HORIZON),
            "scoring_origins": np.asarray(score_pos, dtype=int), "validation_origins": np.asarray(val_pos, dtype=int)}


def audited_fold_plan(matched):
    """Primary fold geometry: the audited python/evaluate_xgboost_physics.folds, imported unmodified.

    `matched` is the matched-sample frame as returned by walk_forward_xgboost.load_matched_data (it needs the
    Date and session_position columns). Positions are zero-based snapshot rows."""
    import sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[1])
    if src not in sys.path:
        sys.path.insert(0, src)
    from evaluate_xgboost_physics import folds          # audited code; imports xgboost at module level
    pos = matched["session_position"].to_numpy(dtype=int)
    p0 = int(pos[0])
    plan = []
    for k, train, score, inner, val in folds(matched):
        plan.append(_plan_entry(k, p0, train["session_position"].to_numpy(), inner["session_position"].to_numpy(),
                                score["session_position"].to_numpy(), val["session_position"].to_numpy()))
    return plan


def same_plan(a, b):
    """True when two fold plans agree exactly in every key."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for key in FOLD_KEYS:
            if not np.array_equal(np.asarray(x[key]), np.asarray(y[key])):
                return False
    return True


def checked_fold_plan(matched):
    """The audited plan, returned only if the independent re-implementation agrees exactly."""
    audited = audited_fold_plan(matched)
    independent = fold_plan(matched["session_position"].to_numpy(dtype=int))
    if not same_plan(audited, independent):
        raise AssertionError("audited folds and independent fold_plan disagree: stop")
    return audited


def fold_plan(matched_positions):
    """Independent cross-check: outer and inner folds from the session positions of the matched rows.

    Reproduces sklearn TimeSeriesSplit(n_splits=4, test_size=252, gap=5) and the inner split of
    python/evaluate_xgboost_physics.folds (inner = outer train minus its last 257 rows, validation = last 252).
    Returns a list of dicts with session positions (zero-based snapshot rows).
    """
    pos = np.asarray(matched_positions, dtype=int)
    n = pos.size
    assert np.all(np.diff(pos) > 0), "matched positions must be strictly increasing"
    plan = []
    for k in range(1, N_SPLITS + 1):
        test_start = n - TEST_SIZE * (N_SPLITS - k + 1)
        train_idx = np.arange(0, test_start - GAP)
        score_idx = np.arange(test_start, test_start + TEST_SIZE)
        inner_idx = train_idx[: -(TEST_SIZE + GAP)]
        val_idx = train_idx[-TEST_SIZE:]
        plan.append(_plan_entry(k, pos[0], pos[train_idx], pos[inner_idx], pos[score_idx], pos[val_idx]))
    return plan


# ------------------------------------------------------------------ fitting
@dataclass
class Fit:
    model: str
    est_window: tuple                 # (first, last) session position of the estimation window
    status: str                       # "ok", "failed" or "fixed" (no estimated parameters)
    params: dict = field(default_factory=dict)       # percent-return scale
    sigma2_0: float = float("nan")                  # start value, percent^2
    backcast: float = float("nan")
    loglik: float = float("nan")
    nobs: int = 0
    k: int = 0
    attempts: list = field(default_factory=list)
    robust_se: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    boundary: bool = False            # B2b lambda at a bound

    @property
    def aic(self):
        return -2 * self.loglik + 2 * self.k

    @property
    def bic(self):
        return -2 * self.loglik + np.log(self.nobs) * self.k

    def persistence(self):
        p = self.params
        if self.model in ("B2_EWMA94", "B2b_EWMA_ML"):
            return 1.0
        return p.get("alpha", 0.0) + p.get("beta", 0.0) if p else float("nan")

    def summary(self):
        per = self.persistence()
        unc = gc.unconditional_variance(self.params["omega"], per) if "omega" in self.params else float("nan")
        return {"model": self.model, "status": self.status, "estimation_window": list(self.est_window),
                "params_percent_scale": self.params, "robust_se": self.robust_se, "sigma2_0": self.sigma2_0,
                "loglik": self.loglik, "nobs": self.nobs, "k": self.k,
                "aic": self.aic, "bic": self.bic,
                "persistence": per, "half_life": gc.half_life(per),
                "unconditional_variance_percent2": unc, "lambda_at_bound": self.boundary,
                "attempts": self.attempts, "diagnostics": self.diagnostics}


def _window(r, est_window):
    a, b = est_window
    assert 0 <= a <= b < len(r), "estimation window outside the series"
    x = UNIT * np.asarray(r[a:b + 1], dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"missing return in estimation window {est_window}: no bridging, abort")
    return x


def recursion_params(fit):
    """(omega, alpha, beta) of the variance recursion on the percent scale."""
    p = fit.params
    if fit.model in ("B2_EWMA94", "B2b_EWMA_ML"):
        lam = p["lambda"]
        return 0.0, 1.0 - lam, lam
    if fit.model == "B3_ARCH1_N":
        return p["omega"], p["alpha"], 0.0
    if fit.model == "B4_GARCH11_N":
        return p["omega"], p["alpha"], p["beta"]
    raise ValueError(fit.model)


def _diagnostics(x, s2):
    z = x / np.sqrt(s2)
    lb = acorr_ljungbox(z, lags=[5, 10, 22], return_df=True)
    lb2 = acorr_ljungbox(z * z, lags=[5, 10, 22], return_df=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        lm, lm_p, _, _ = het_arch(z, nlags=5)
    return {"ljung_box_z": {str(k): [float(lb.lb_stat[k]), float(lb.lb_pvalue[k])] for k in (5, 10, 22)},
            "ljung_box_z2": {str(k): [float(lb2.lb_stat[k]), float(lb2.lb_pvalue[k])] for k in (5, 10, 22)},
            "arch_lm_z_5": [float(lm), float(lm_p)], "mean_z2": float(np.mean(z * z))}


def _ewma_nll(x, lam, bc):
    return gc.gaussian_nll(x, gc.ewma_variance(x, lam, bc))


def _arch_fit(x, model, start, fitter=None):
    """One arch estimation attempt; returns the arch result or raises."""
    am = arch_model(x, mean="Zero", vol="ARCH" if model == "B3_ARCH1_N" else "GARCH", p=1,
                    q=0 if model == "B3_ARCH1_N" else 1, dist="normal", rescale=False)
    sv = None
    if start is not None:
        var = float(np.mean(x * x))
        a, b = start
        sv = np.array([var * (1 - a), a]) if model == "B3_ARCH1_N" else np.array([var * (1 - a - b), a, b])
    return (fitter or (lambda m, s: m.fit(starting_values=s, disp="off")))(am, sv)


def fit_model(model, r, est_window, fitter=None):
    """Fit one F2 model on r[est_window[0] .. est_window[1]] (decimal log returns). Training data only."""
    x = _window(r, est_window)
    bc = gc.backcast(x)
    f = Fit(model=model, est_window=tuple(int(v) for v in est_window), status="fixed", backcast=bc, nobs=x.size)
    if model == "B1_HV22":
        return f
    if model in ("B2_EWMA94", "B2b_EWMA_ML"):
        if model == "B2_EWMA94":
            lam = LAMBDA_FIXED
        else:
            res = optimize.minimize_scalar(lambda v: _ewma_nll(x, v, bc), bounds=LAMBDA_BOUNDS, method="bounded",
                                           options={"xatol": 1e-10})
            # Bounded Brent search stops just inside a bound; compare with both endpoints explicitly.
            cands = [float(res.x), *LAMBDA_BOUNDS]
            nlls = [_ewma_nll(x, v, bc) for v in cands]
            i = int(np.argmin(nlls))
            lam = cands[i]
            f.k, f.status = 1, "ok" if res.success else "failed"
            f.boundary = i > 0
            f.attempts = [{"start": "bounded scalar search plus both bounds", "success": bool(res.success),
                           "interior_candidate": cands[0]}]
        f.params = {"lambda": lam}
        f.sigma2_0 = bc
        s2 = gc.ewma_variance(x, lam, bc)
        f.loglik = -gc.gaussian_nll(x, s2)
        f.diagnostics = _diagnostics(x, s2)
        return f
    names = ["omega", "alpha"] + ([] if model == "B3_ARCH1_N" else ["beta"])
    f.k = len(names)
    for start in RETRY_STARTS:
        try:
            res = _arch_fit(x, model, start, fitter)
            flag = int(res.convergence_flag)
        except Exception as exc:              # numerical failure counts as a failed start
            f.attempts.append({"start": start, "convergence_flag": None, "error": repr(exc)})
            continue
        f.attempts.append({"start": start, "convergence_flag": flag})
        if flag == 0:
            vals = res.params.to_numpy()
            f.params = dict(zip(names, map(float, vals)))
            f.robust_se = dict(zip(names, map(float, res.std_err.to_numpy())))
            f.loglik = float(res.loglikelihood)
            w, a, b = recursion_params(f)
            f.sigma2_0 = gc.arch_start(w, a, 0.0, b, bc)
            f.diagnostics = _diagnostics(x, gc.garch_variance(x, w, a, b, f.sigma2_0))
            f.status = "ok"
            return f
    f.status = "failed"                      # no substitution
    return f


# ---------------------------------------------------------------- forecasting
def filter_variance(fit, r, last):
    """Causal pass with frozen parameters: sigma2[p] = Var(x[p] | x up to p-1) for p = first .. last,
    and the one-step forecast sigma2_{p+1|p} for each p. Percent^2 units. Uses r[first .. last] only."""
    first = fit.est_window[0]
    x = UNIT * np.asarray(r[first:last + 1], dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("missing return in the state-update path: abort")
    w, a, b = recursion_params(fit)
    s2 = gc.garch_variance(x, w, a, b, fit.sigma2_0)
    return s2, w + a * x * x + b * s2


def forecast(fit, r, origins, fold=None, secondary=False):
    """Forecasts at session positions `origins` (all after the estimation window).

    Returns dict: var_path (n x 5, decimal^2), rv5 (primary, decimal), and rv5_secondary when requested.
    """
    origins = np.asarray(origins, dtype=int)
    if fit.status == "failed":
        raise RuntimeError(f"{fit.model} failed in this fold: no forecast, no substitution")
    if np.any(origins <= fit.est_window[1]):
        raise ValueError("forecast origins must lie after the estimation window (parameters are frozen)")
    if fit.model == "B1_HV22":
        r = np.asarray(r, dtype=float)
        rv22 = np.array([np.sqrt(np.sum(r[t - 21:t + 1] ** 2)) for t in origins])
        if not np.all(np.isfinite(rv22)) or origins.min() < 21:
            raise ValueError("RV22 needs 22 finite returns ending at the origin")
        var_path = np.repeat((rv22 ** 2 / 22)[:, None], HORIZON, axis=1)
        out = {"var_path": var_path, "rv5": np.sqrt(5 / 22) * rv22}
        if secondary:
            out["rv5_secondary"] = np.full(origins.size, np.nan)
        return out
    _, s_next = filter_variance(fit, r, int(origins.max()))
    nxt = s_next[origins - fit.est_window[0]]                    # sigma2_{t+1|t}, percent^2
    w, a, b = recursion_params(fit)
    path = np.empty((origins.size, HORIZON))
    path[:, 0] = nxt
    for h in range(1, HORIZON):
        path[:, h] = w + (a + b) * path[:, h - 1]                # EWMA: w = 0, a + b = 1 -> flat
    var_path = path / UNIT ** 2
    out = {"var_path": var_path, "rv5": np.sqrt(var_path.sum(axis=1))}
    if secondary:
        out["rv5_secondary"] = secondary_mapping(fit, nxt, fold)
    return out


def secondary_mapping(fit, sigma2_next, fold, paths=SIM_PATHS):
    """E[sqrt(sum_{h=1..5} r_{t+h}^2) | F_t] by Monte Carlo with Gaussian innovations (decimal units).
    One RandomState per (fold, model); origins drawn in the given order."""
    rng = np.random.RandomState(SIM_SEED + 100 * int(fold) + MODEL_INDEX[fit.model])
    w, a, b = recursion_params(fit)
    out = np.empty(len(sigma2_next))
    for i, s0 in enumerate(sigma2_next):
        s = np.full(paths, s0)
        cum = np.zeros(paths)
        for _ in range(HORIZON):
            e2 = s * rng.standard_normal(paths) ** 2
            cum += e2
            s = w + a * e2 + b * s
        out[i] = np.mean(np.sqrt(cum)) / UNIT
    return out

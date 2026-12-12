"""Reference conditional-variance recursions for the finance stream (F0).

Pure NumPy/SciPy, no market data. These functions are the project's own
independent implementation; they are cross-checked against the `arch`
package and against Mathematica in python/finance/test_f0_synthetic.py and
mathematica/finance/F0_synthetic_garch.wl.

Conventions
-----------
* eps[t] is the return innovation at session t (zero conditional mean).
* sigma2[t] = Var(eps[t] | returns up to t-1); it uses eps[t-1] and sigma2[t-1].
* sigma2[0] is supplied by the caller (initialisation policy is explicit).
* Returns are passed in whatever scale the caller chooses (decimal or percent);
  variances are in the squared units of eps.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special


# ---------------------------------------------------------------- recursions
def gjr_variance(eps, omega, alpha, gamma, beta, sigma2_0):
    """GJR-GARCH(1,1,1); gamma = 0 gives GARCH(1,1); beta = gamma = 0 gives ARCH(1)."""
    eps = np.asarray(eps, dtype=float)
    s2 = np.empty(eps.size)
    s2[0] = sigma2_0
    for t in range(1, eps.size):
        e = eps[t - 1]
        s2[t] = omega + (alpha + gamma * (e < 0)) * e * e + beta * s2[t - 1]
    return s2


def garch_variance(eps, omega, alpha, beta, sigma2_0):
    return gjr_variance(eps, omega, alpha, 0.0, beta, sigma2_0)


def ewma_variance(eps, lam, sigma2_0):
    """RiskMetrics EWMA: sigma2[t] = lam*sigma2[t-1] + (1-lam)*eps[t-1]^2."""
    return gjr_variance(eps, 0.0, 1.0 - lam, 0.0, lam, sigma2_0)


def egarch_variance(eps, omega, alpha, gamma, beta, sigma2_0, e_abs_z=np.sqrt(2 / np.pi)):
    """Nelson (1991) EGARCH(1,1) in the `arch` parameterisation:
    ln s2[t] = omega + alpha(|z[t-1]| - E|z|) + gamma z[t-1] + beta ln s2[t-1]."""
    eps = np.asarray(eps, dtype=float)
    ls2 = np.empty(eps.size)
    ls2[0] = np.log(sigma2_0)
    for t in range(1, eps.size):
        z = eps[t - 1] / np.exp(0.5 * ls2[t - 1])
        ls2[t] = omega + alpha * (abs(z) - e_abs_z) + gamma * z + beta * ls2[t - 1]
    return np.exp(ls2)


def backcast(eps, tau=75):
    """`arch` backcast: EWMA-weighted mean of the first tau squared returns."""
    eps = np.asarray(eps, dtype=float)
    tau = min(tau, eps.size)
    w = 0.94 ** np.arange(tau)
    w /= w.sum()
    return float(w @ eps[:tau] ** 2)


def arch_start(omega, alpha, gamma, beta, bc):
    """`arch` start-value convention (verified against arch 9.0.0 in F0): the backcast
    replaces both the pre-sample squared shock and the pre-sample variance, so
    sigma2[0] = omega + (alpha + gamma/2 + beta) * bc. It depends on the parameters."""
    return omega + (alpha + 0.5 * gamma + beta) * bc


# ------------------------------------------------------------------ simulate
def std_t(rng, nu, size):
    """Student-t draws rescaled to unit variance (requires nu > 2)."""
    return rng.standard_t(nu, size) * np.sqrt((nu - 2) / nu)


def simulate_gjr(n, omega, alpha, gamma, beta, rng, burn=1000, nu=None):
    z = rng.standard_normal(n + burn) if nu is None else std_t(rng, nu, n + burn)
    eps = np.empty(n + burn)
    s2 = np.empty(n + burn)
    persistence = alpha + gamma / 2 + beta  # valid for symmetric z
    s2[0] = omega / (1 - persistence)
    eps[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, n + burn):
        e = eps[t - 1]
        s2[t] = omega + (alpha + gamma * (e < 0)) * e * e + beta * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * z[t]
    return eps[burn:], s2[burn:]


def simulate_egarch(n, omega, alpha, gamma, beta, rng, burn=1000):
    z = rng.standard_normal(n + burn)
    ls2 = np.empty(n + burn)
    ls2[0] = omega / (1 - beta)
    for t in range(1, n + burn):
        ls2[t] = omega + alpha * (abs(z[t - 1]) - np.sqrt(2 / np.pi)) + gamma * z[t - 1] + beta * ls2[t - 1]
    s2 = np.exp(ls2)
    return (np.sqrt(s2) * z)[burn:], s2[burn:]


# -------------------------------------------------------------- likelihoods
def gaussian_nll(eps, s2):
    """Negative Gaussian (quasi-)log-likelihood, full constant included."""
    return 0.5 * float(np.sum(np.log(2 * np.pi) + np.log(s2) + eps * eps / s2))


def std_t_nll(eps, s2, nu):
    """Negative log-likelihood with unit-variance Student-t innovations (nu > 2)."""
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return float(-np.sum(c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(eps * eps / (s2 * (nu - 2)))))


def fit_garch_qmle(eps, init="backcast", x0=(None, 0.05, 0.90)):
    """Gaussian QMLE of GARCH(1,1) with an explicit start-value policy.

    init: "arch" (sigma2_0 = omega + (alpha+beta)*backcast, the arch convention),
          "sample" (sigma2_0 = sample mean of eps^2) or a float (fixed sigma2_0).
    Returns dict(omega, alpha, beta, nll, success, message).
    """
    eps = np.asarray(eps, dtype=float)
    bc = backcast(eps)
    var = float(np.mean(eps**2))
    start = np.array([x0[0] if x0[0] is not None else var * (1 - x0[1] - x0[2]), x0[1], x0[2]])

    def s0_of(w, a, b):
        return arch_start(w, a, 0.0, b, bc) if init == "arch" else var if init == "sample" else float(init)

    def nll(p):
        w, a, b = p
        return gaussian_nll(eps, garch_variance(eps, w, a, b, s0_of(w, a, b)))

    cons = [{"type": "ineq", "fun": lambda p: 1 - 1e-6 - p[1] - p[2]}]
    bounds = [(1e-10 * var, 10 * var), (0.0, 1.0), (0.0, 1.0)]
    res = optimize.minimize(nll, start, method="SLSQP", bounds=bounds, constraints=cons,
                            options={"ftol": 1e-12, "maxiter": 1000})
    w, a, b = res.x
    return {"omega": w, "alpha": a, "beta": b, "nll": float(res.fun),
            "success": bool(res.success), "message": res.message, "sigma2_0": s0_of(w, a, b)}


# ---------------------------------------------------------------- forecasts
def gjr_multistep(sigma2_next, omega, alpha, gamma, beta, horizon):
    """Analytic E[sigma2_{t+h} | F_t], h = 1..horizon, given sigma2_{t+1}.
    Uses E[I(z<0) z^2] = 1/2, valid for symmetric unit-variance innovations."""
    phi = alpha + gamma / 2 + beta
    out = np.empty(horizon)
    out[0] = sigma2_next
    for h in range(1, horizon):
        out[h] = omega + phi * out[h - 1]
    return out


def rv_forecast(variance_path):
    """Primary five-session mapping: sqrt of the sum of conditional variance forecasts."""
    return float(np.sqrt(np.sum(variance_path)))


def half_life(persistence):
    """Shock half-life in sessions; defined only for 0 < persistence < 1."""
    if not 0 < persistence < 1:
        return float("nan")
    return float(np.log(0.5) / np.log(persistence))


def unconditional_variance(omega, persistence):
    return float(omega / (1 - persistence)) if persistence < 1 else float("inf")

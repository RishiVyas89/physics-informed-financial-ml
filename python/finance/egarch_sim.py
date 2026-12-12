"""Seeded EGARCH(1,1) multi-step simulation (open item OI-1). Primary implementation for F3.

Model (protocol A4/A5, Nelson 1991, arch sign conventions):
    ln s2[t+1] = omega + alpha (|z[t]| - E|z|) + gamma z[t] + beta ln s2[t],   eps[t] = sqrt(s2[t]) z[t]
with unit-variance innovations z. The protocol centres |z| with E|z| under the innovation distribution
(`centre="model"`). arch 9.0.0 always uses sqrt(2/pi) (`centre="gaussian"`); the two are the same model with
omega_arch = omega_model + alpha (sqrt(2/pi) - E|z|), see `omega_for_arch`.

Why: arch's `random_state` seeds only the bootstrap method, so `method="simulation"` is not reproducible (OI-1).
Here every draw comes from one numpy RandomState per (fold, model), seed 20261211 + 100*fold + model_index,
drawn origin by origin in a fixed (paths, horizon) layout -- the same layout arch requests from an `rng`
callable, which is how arch serves as the cross-check.

No market data is read by this module.
"""
from __future__ import annotations

import numpy as np
from scipy import special

SEED_BASE = 20261211
HORIZON = 5


# ----------------------------------------------------------------- innovations
def e_abs_z(dist, nu=None):
    """E|z| for a unit-variance innovation."""
    if dist == "normal":
        return float(np.sqrt(2 / np.pi))
    if dist == "t":
        # standardised t: z = t_nu * sqrt((nu-2)/nu); E|t_nu| = 2 sqrt(nu) Gamma((nu+1)/2) / (sqrt(pi) (nu-1) Gamma(nu/2))
        return float(np.sqrt((nu - 2) / np.pi) * np.exp(special.gammaln((nu - 1) / 2) - special.gammaln(nu / 2)))
    if dist == "ged":
        # unit-variance GED with shape nu: E|z| = Gamma(2/nu) / sqrt(Gamma(1/nu) Gamma(3/nu))
        return float(np.exp(special.gammaln(2 / nu) - 0.5 * (special.gammaln(1 / nu) + special.gammaln(3 / nu))))
    raise ValueError(dist)


def draw(rs, dist, size, nu=None):
    """Unit-variance innovations from a numpy RandomState."""
    if dist == "normal":
        return rs.standard_normal(size)
    if dist == "t":
        return rs.standard_t(nu, size) * np.sqrt((nu - 2) / nu)
    raise ValueError(dist)


def omega_for_arch(omega, alpha, dist, nu=None):
    """Convert omega (model-centred |z|) to arch's omega (|z| centred with sqrt(2/pi))."""
    return omega + alpha * (np.sqrt(2 / np.pi) - e_abs_z(dist, nu))


def rng_for(fold, model_index):
    return np.random.RandomState(SEED_BASE + 100 * int(fold) + int(model_index))


# ----------------------------------------------------------------- simulation
def simulate_paths(lns2_next, omega_eff, alpha, gamma, beta, z):
    """Variance paths s2[t+h], h = 1..H, from ln s2[t+1] (known at t) and shocks z of shape (paths, H).
    omega_eff = omega - alpha * c already contains the centring constant c of |z|.
    z[:, h-1] is the innovation of session t+h; it drives s2[t+h+1]. The last column only enters the
    returns eps[t+H], exactly as in arch's simulation forecast."""
    paths, horizon = z.shape
    ln = np.empty((paths, horizon))
    ln[:, 0] = lns2_next
    for h in range(1, horizon):
        zp = z[:, h - 1]
        ln[:, h] = omega_eff + alpha * np.abs(zp) + gamma * zp + beta * ln[:, h - 1]
    s2 = np.exp(ln)
    return s2, np.sqrt(s2) * z


def forecast_origin(lns2_next, params, dist, rs, nu=None, paths=10_000, horizon=HORIZON, centre="model"):
    """One origin: returns dict with the mean variance path (primary input), and E sqrt(sum eps^2) (secondary).
    params = (omega, alpha, gamma, beta) in the chosen centring."""
    omega, alpha, gamma, beta = params
    cz = e_abs_z(dist, nu) if centre == "model" else np.sqrt(2 / np.pi)
    z = draw(rs, dist, (paths, horizon), nu)
    s2, eps = simulate_paths(lns2_next, omega - alpha * cz, alpha, gamma, beta, z)
    cum = np.sum(eps * eps, axis=1)
    return {"var_path": s2.mean(axis=0), "sum_var": float(s2.sum(axis=1).mean()),
            "sum_var_se": float(s2.sum(axis=1).std(ddof=1) / np.sqrt(paths)),
            "expected_rv": float(np.sqrt(cum).mean()), "z": z}


def forecast_origins(lns2_next, params, dist, fold, model_index, nu=None, paths=10_000, horizon=HORIZON,
                     centre="model"):
    """All origins of one (fold, model), in the given order, from one seeded RandomState."""
    rs = rng_for(fold, model_index)
    out = [forecast_origin(v, params, dist, rs, nu, paths, horizon, centre) for v in np.atleast_1d(lns2_next)]
    return {"var_path": np.array([o["var_path"] for o in out]),
            "sum_var": np.array([o["sum_var"] for o in out]),
            "expected_rv": np.array([o["expected_rv"] for o in out])}


# ----------------------------------------------------------------- Gaussian exact moments (for verification)
def gaussian_mgf_g(s, alpha, gamma, c):
    """E exp(s (alpha (|z| - c) + gamma z)), z ~ N(0,1) (folded-normal moment generating function)."""
    a, b = s * alpha, s * gamma
    from scipy.stats import norm
    return float(np.exp(-a * c) * (np.exp((a + b) ** 2 / 2) * norm.cdf(a + b) + np.exp((a - b) ** 2 / 2) * norm.cdf(a - b)))


def gaussian_exact_var_path(lns2_next, omega, alpha, gamma, beta, horizon=HORIZON):
    """Exact E[s2[t+h] | F_t], h = 1..H, for Gaussian EGARCH(1,1) with model centring c = sqrt(2/pi):
    ln s2[t+h] = omega (1 + ... + beta^(h-2)) + beta^(h-1) ln s2[t+1] + sum_j beta^(h-1-j) g(z[t+j])."""
    c = np.sqrt(2 / np.pi)
    out = [float(np.exp(lns2_next))]
    for h in range(2, horizon + 1):
        det = omega * sum(beta ** k for k in range(h - 1)) + beta ** (h - 1) * lns2_next
        prod = np.prod([gaussian_mgf_g(beta ** (h - 1 - j), alpha, gamma, c) for j in range(1, h)])
        out.append(float(np.exp(det) * prod))
    return np.array(out)

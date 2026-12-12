"""F5 one-day VaR/ES: risk measures, backtests and scoring rules (protocol v1.0 `risk_F5_outline`).

Conventions (clarification log CL-11 to CL-16):
* Loss L_{t+1} = -r_{t+1} (decimal). VaR and ES are reported as positive loss quantities at level a (0.95, 0.99);
  the tail probability is p = 1 - a. Exceedance I = 1{L > VaR}.
* Parametric one-day forecasts use zero conditional mean and the model's own unit-variance innovation law:
  VaR = sigma q_a, ES = sigma E[z | z > q_a] (symmetric laws, so the loss tail equals the return tail).
* Historical simulation: trailing 500 losses ending at the origin; VaR = k-th largest, ES = mean of the k largest,
  k = ceil(500 p) (25 at 95%, 5 at 99%).
* Kupiec POF and Christoffersen independence / conditional coverage LRs with 0 log 0 = 0; Christoffersen
  transitions only between consecutive sessions in one scoring fold; independence (and hence conditional
  coverage) "not defined" when no exceedance has an eligible successor.
* Pinball loss at level a for the loss quantile; FZ0 (Patton, Ziegel and Chen 2019) on returns, v = -VaR, e = -ES.
* McNeil-Frey (2000) exceedance residuals, one-sided bootstrap test (Efron-Tibshirani mean-zero bootstrap).
* Acerbi-Szekely (2014) Z2 by simulation from each model's predictive law (secondary).

No market data is read by this module.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special, stats

LEVELS = (0.95, 0.99)
HS_WINDOW = 500


# ---------------------------------------------------------------- unit-variance innovation laws
def _t_scale(nu):
    return math.sqrt((nu - 2.0) / nu)


def _ged_scale(nu):
    return math.sqrt(math.exp(special.gammaln(1 / nu) - special.gammaln(3 / nu)))


def quantile_es(dist, a, nu=None):
    """(q, es) of a unit-variance law at level a: q = F^{-1}(a), es = E[z | z > q]."""
    if dist == "normal":
        q = stats.norm.ppf(a)
        return float(q), float(stats.norm.pdf(q) / (1 - a))
    if dist == "t":
        s = _t_scale(nu)
        tq = stats.t.ppf(a, nu)
        es_raw = stats.t.pdf(tq, nu) / (1 - a) * (nu + tq ** 2) / (nu - 1)
        return float(s * tq), float(s * es_raw)
    if dist == "ged":
        s = _ged_scale(nu)
        q = stats.gennorm.ppf(a, nu, scale=s)
        tail = integrate.quad(lambda x: x * stats.gennorm.pdf(x, nu, scale=s), q, np.inf, limit=200)[0]
        return float(q), float(tail / (1 - a))
    raise ValueError(dist)


def draw(rs, dist, size, nu=None):
    """Unit-variance innovations: the same constructions as egarch_sim.draw (re-used, not re-implemented)."""
    import egarch_sim
    return egarch_sim.draw(rs, dist, size, nu)


def parametric_var_es(sigma, dist, a, nu=None):
    """VaR and ES (positive losses) for zero-mean returns sigma * z, z of unit variance."""
    q, e = quantile_es(dist, a, nu)
    sigma = np.asarray(sigma, dtype=float)
    return sigma * q, sigma * e


def hs_var_es(r, origins, a, window=HS_WINDOW):
    """Historical simulation on losses -r[t-window+1 .. t] for each origin t (decimal returns)."""
    k = math.ceil(window * (1 - a) - 1e-12)
    var, es = np.empty(len(origins)), np.empty(len(origins))
    for i, t in enumerate(origins):
        lo = t - window + 1
        if lo < 1:
            raise ValueError("historical window starts before the first return")
        loss = -np.asarray(r[lo:t + 1], dtype=float)
        if not np.all(np.isfinite(loss)):
            raise ValueError("missing return in the historical window")
        top = np.sort(loss)[::-1][:k]
        var[i], es[i] = top[-1], top.mean()
    return var, es


# ---------------------------------------------------------------- VaR backtests
def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(hits, a):
    """Kupiec (1995) proportion-of-failures LR, chi2(1)."""
    hits = np.asarray(hits, dtype=bool)
    n, x = hits.size, int(hits.sum())
    p = 1 - a
    pi = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return {"n": n, "exceedances": x, "rate": pi, "expected": n * p, "lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def transitions(hits, positions, folds):
    """Christoffersen transition counts n_ij (state i at t -> j at t+1), using only pairs that are consecutive
    sessions (position + 1) inside the same scoring fold."""
    hits = np.asarray(hits, dtype=int)
    positions, folds = np.asarray(positions), np.asarray(folds)
    ok = (np.diff(positions) == 1) & (folds[1:] == folds[:-1])
    a, b = hits[:-1][ok], hits[1:][ok]
    n = np.zeros((2, 2), dtype=int)
    for i in (0, 1):
        for j in (0, 1):
            n[i, j] = int(np.sum((a == i) & (b == j)))
    return n


def christoffersen(hits, positions, folds, a):
    """Christoffersen (1998) independence LR (chi2(1)) and conditional coverage LR_cc = LR_pof + LR_ind (chi2(2)).
    LR_pof in LR_cc is computed on the same transition sample (the first observation of each run of consecutive
    sessions is the conditioning state). Not defined when no exceedance has an eligible successor."""
    n = transitions(hits, positions, folds)
    n00, n01, n10, n11 = n[0, 0], n[0, 1], n[1, 0], n[1, 1]
    out = {"n00": int(n00), "n01": int(n01), "n10": int(n10), "n11": int(n11)}
    if n10 + n11 == 0 or n00 + n01 == 0:
        out.update({"lr_ind": None, "p_ind": None, "lr_cc": None, "p_cc": None,
                    "note": "not defined: no exceedance-to-exceedance transition is possible"})
        return out
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / n.sum()
    ll_ind = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    ll_0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    lr_ind = max(-2 * (ll_0 - ll_ind), 0.0)
    p = 1 - a
    ll_p = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    lr_cc = max(-2 * (ll_p - ll_ind), 0.0)
    out.update({"pi01": pi01, "pi11": pi11, "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
                "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))})
    return out


def christoffersen_mc(hits, positions, folds, a, rs, reps=10_000):
    """Monte Carlo p-values (Dufour 2006) for the Christoffersen LRs, reported next to the asymptotic ones because
    LR_ind is badly sized at ~1,000 sessions (synthetic check). Same positions and folds; hits simulated i.i.d.
    Bernoulli with the observed rate (independence null) and with p = 1 - a (conditional-coverage null).
    p = (1 + #{LR_sim >= LR_obs}) / (1 + reps); a simulated LR that is not defined counts as 0."""
    obs = christoffersen(hits, positions, folds, a)
    if obs["lr_ind"] is None:
        return {"p_ind_mc": None, "p_cc_mc": None}
    n = len(hits)
    rate = float(np.mean(hits))
    ge_i = ge_c = 0
    for _ in range(reps):
        si = christoffersen(rs.random_sample(n) < rate, positions, folds, a)
        sc = christoffersen(rs.random_sample(n) < 1 - a, positions, folds, a)
        ge_i += (si["lr_ind"] or 0.0) >= obs["lr_ind"] - 1e-12
        ge_c += (sc["lr_cc"] or 0.0) >= obs["lr_cc"] - 1e-12
    return {"p_ind_mc": (1 + ge_i) / (1 + reps), "p_cc_mc": (1 + ge_c) / (1 + reps)}


# ---------------------------------------------------------------- scoring rules
def pinball(loss, var, a):
    """Quantile (tick) loss for the level-a quantile of the loss: (a - 1{L <= VaR}) (L - VaR) >= 0."""
    loss, var = np.asarray(loss, dtype=float), np.asarray(var, dtype=float)
    return (a - (loss <= var)) * (loss - var)


def fz0(loss, var, es, a):
    """FZ0 joint VaR-ES loss (Patton, Ziegel and Chen 2019) for the lower tail of returns Y = -L at probability
    p = 1 - a, with v = -VaR < 0 and e = -ES <= v:
        FZ0 = -1/(p e) 1{Y <= v} (v - Y) + v/e + log(-e) - 1."""
    y, v, e = -np.asarray(loss, float), -np.asarray(var, float), -np.asarray(es, float)
    if np.any(e >= 0):
        raise ValueError("FZ0 needs ES > 0 (e < 0)")
    p = 1 - a
    return -1 / (p * e) * (y <= v) * (v - y) + v / e + np.log(-e) - 1


# ---------------------------------------------------------------- ES backtests
def mcneil_frey(loss, var, es, sigma, rs, reps=10_000):
    """McNeil and Frey (2000): on exceedances, residuals R = (L - ES) / sigma (sigma = 1 for historical simulation)
    have mean zero under a correct ES. One-sided test against mean > 0 (ES too low), bootstrapping the t statistic
    from the residuals centred to mean zero (Efron and Tibshirani 1993, sec. 16.4)."""
    loss, var, es, sigma = (np.asarray(v, float) for v in (loss, var, es, sigma))
    hit = loss > var
    res = (loss[hit] - es[hit]) / sigma[hit]
    m = res.size
    out = {"exceedances": int(m), "mean_residual": float(res.mean()) if m else None}
    if m < 2 or np.std(res, ddof=1) == 0:
        out.update({"t": None, "p_value": None, "note": "not defined: fewer than two exceedances"})
        return out
    t_obs = res.mean() / (res.std(ddof=1) / math.sqrt(m))
    c = res - res.mean()
    idx = rs.randint(0, m, size=(reps, m))
    bs = c[idx]
    sd = bs.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_bs = np.where(sd > 0, bs.mean(axis=1) / (sd / math.sqrt(m)), 0.0)
    out.update({"t": float(t_obs), "p_value": float((1 + np.sum(t_bs >= t_obs)) / (1 + reps))})
    return out


def acerbi_szekely_z2(loss, var, es, a):
    """Z2 = sum(L I / ES) / (T p) - 1, with I = 1{L > VaR}. E[Z2] = 0 under the model; large values reject."""
    loss, var, es = (np.asarray(v, float) for v in (loss, var, es))
    p = 1 - a
    return float(np.sum(loss * (loss > var) / es) / (loss.size * p) - 1)


def z2_test(loss, var, es, a, sampler, rs, sims=10_000):
    """Simulation p-value for Z2: sampler(rs, sims) returns a (sims, T) array of losses drawn from each origin's
    predictive law; p = (1 + #{Z2_sim >= Z2_obs}) / (1 + sims)."""
    z_obs = acerbi_szekely_z2(loss, var, es, a)
    p = 1 - a
    zs = np.empty(sims)
    done = 0
    while done < sims:                                          # chunks keep memory bounded
        k = min(1000, sims - done)
        L = sampler(rs, k)
        zs[done:done + k] = np.sum(L * (L > var) / es, axis=1) / (loss.size * p) - 1
        done += k
    return {"z2": z_obs, "p_value": float((1 + np.sum(zs >= z_obs)) / (1 + sims)),
            "sim_mean": float(zs.mean()), "sim_q95": float(np.quantile(zs, 0.95))}

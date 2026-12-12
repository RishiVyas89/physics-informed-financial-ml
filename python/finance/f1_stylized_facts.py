"""F1 stylized facts of S&P 500 daily log returns: descriptive analysis and inference.

Descriptive only: no forecasting, no forecast-comparison model fitting and no outer-fold
scoring. Distribution fits (Normal, Student-t) are descriptive i.i.d. summaries.

Samples (session positions p in the approved snapshot):
  D   full development, p = 0..2989            -> "full-development descriptive"
  T_k training-only window M of outer fold k,   -> "training-only"
      p = 483..{1976, 2228, 2485, 2737}
  Physics-feature analyses use the 2,502 matched rows (features are rolling-window
  statistics; overlapping windows are never treated as independent).

Inference is dependence-aware: moving-block bootstrap (fixed seeds) and HAC / robust
autocorrelation standard errors. Writes aggregate values only (no dates, no per-origin
values) to results/tables/finance/f1_python.json.

    .venv-finance\\Scripts\\python.exe python/finance/f1_stylized_facts.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "finance"))
from hurst_dfa import dfa, hurst  # noqa: E402  (project DFA, same settings as the features)
import garch_core as gc  # noqa: E402

SNAPSHOT = ROOT / "data" / "processed" / "ml_dataset_v1_all_physics_dev.csv"
SHA = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29"
OUT = ROOT / "results" / "tables" / "finance" / "f1_python.json"
SEED = 20261212
B = 2000
RET_BLOCKS = (20, 60, 120)
FEATURE_BLOCKS = (63, 126, 252)
MAX_LAG = 100
TRAIN_END = {1: 1976, 2: 2228, 3: 2485, 4: 2737}   # verified in F0 (estimation_end_pos)
P0 = 483                                             # first matched origin
PHYSICS = ["hurst_r_252", "hurst_r_504", "hurst_abs_r_252", "hurst_abs_r_504",
           "pe_r_252_m3", "pe_r_252_m4", "pe_r_504_m3", "pe_r_504_m4",
           "pe_abs_r_252_m3", "pe_abs_r_252_m4", "pe_abs_r_504_m3", "pe_abs_r_504_m4",
           "diff_raw_252", "diff_raw_504", "diff_centered_252", "diff_centered_504"]


# ------------------------------------------------------------------ helpers
def to_plain(v):
    if isinstance(v, dict):
        return {str(k): to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [to_plain(x) for x in list(v)]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def block_indices(n, length, rng):
    """Moving-block bootstrap index vector of length n (non-circular blocks)."""
    length = min(length, n)
    starts = rng.integers(0, n - length + 1, size=int(np.ceil(n / length)))
    return np.concatenate([np.arange(s, s + length) for s in starts])[:n]


def block_ci(rows, stat, lengths, seed, reps=B):
    """Percentile 95% intervals of stat(rows[idx]) for each block length. rows: (n, ...) array."""
    out = {}
    for length in lengths:
        rng = np.random.default_rng(seed + length)
        draws = np.array([stat(rows[block_indices(len(rows), length, rng)]) for _ in range(reps)])
        out[str(length)] = np.nanquantile(draws, [0.025, 0.975], axis=0)
    return out


def moments(x):
    x = np.asarray(x, float)
    return np.array([x.mean(), x.std(ddof=1), stats.skew(x, bias=False), stats.kurtosis(x, bias=False)])


def acf(x, max_lag=MAX_LAG):
    x = np.asarray(x, float) - np.mean(x)
    g0 = x @ x
    return np.array([x[k:] @ x[:-k] / g0 for k in range(1, max_lag + 1)])


def robust_acf_se(x, max_lag=MAX_LAG):
    """Heteroskedasticity-robust s.e. of sample autocorrelations (valid under ARCH-type
    dependence of an uncorrelated series): se_k = sqrt(sum x_t^2 x_{t-k}^2) / sum x_t^2."""
    x = np.asarray(x, float) - np.mean(x)
    g0 = x @ x
    return np.array([np.sqrt(np.sum(x[k:] ** 2 * x[:-k] ** 2)) / g0 for k in range(1, max_lag + 1)])


def robust_q(x, m):
    """Robust portmanteau: sum_{k<=m} (rho_k / se_k)^2 ~ chi2(m) under no autocorrelation."""
    z = acf(x, m) / robust_acf_se(x, m)
    q = float(np.sum(z**2))
    return q, float(stats.chi2.sf(q, m))


def hill(losses, k):
    """Hill estimate of the tail index alpha from the k largest positive values."""
    x = np.sort(np.asarray(losses, float))[::-1]
    x = x[x > 0]
    h = np.mean(np.log(x[:k])) - np.log(x[k])
    return 1.0 / h


def lagged_corr(r, k, f=np.square):
    """corr(r_t, f(r_{t+k})) for k >= 1."""
    return float(np.corrcoef(r[:-k], f(r[k:]))[0, 1])


# ------------------------------------------------------------------ analysis
def distribution_block(r, label, seed):
    n = r.size
    m = moments(r)
    ci = block_ci(r, moments, RET_BLOCKS, seed)
    hac = sm.OLS(r, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
    mu, s = norm_fit = stats.norm.fit(r)
    nu, loc, scale = stats.t.fit(r)
    ll_n = stats.norm.logpdf(r, mu, s).sum()
    ll_t = stats.t.logpdf(r, nu, loc, scale).sum()
    z = (r - m[0]) / m[1]
    q = np.quantile(r, [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999])
    k2 = max(10, int(round(0.02 * n)))
    return {
        "label": label, "n": n,
        "mean": m[0], "sd": m[1], "skewness": m[2], "excess_kurtosis": m[3],
        "min": r.min(), "max": r.max(),
        "quantiles_0.1_1_5_50_95_99_99.9pct": q,
        "block_bootstrap_95ci_mean_sd_skew_exkurt": ci,
        "mean_hac_t_nw20": float(hac.tvalues[0]), "mean_hac_p_nw20": float(hac.pvalues[0]),
        "normal_fit": {"mu": mu, "sigma": s, "loglik": ll_n},
        "student_t_fit": {"nu": nu, "loc": loc, "scale": scale, "loglik": ll_t,
                          "implied_sd": scale * np.sqrt(nu / (nu - 2)) if nu > 2 else np.inf},
        "aic_normal_minus_t": (2 * 2 - 2 * ll_n) - (2 * 3 - 2 * ll_t),
        "fit_note": "i.i.d. likelihoods ignore volatility clustering; descriptive comparison only",
        "tail_fraction_abs_z_gt_3": float(np.mean(np.abs(z) > 3)), "normal_expected_gt_3": 2 * stats.norm.sf(3),
        "tail_fraction_abs_z_gt_4": float(np.mean(np.abs(z) > 4)), "normal_expected_gt_4": 2 * stats.norm.sf(4),
        "hill_k_2pct": k2, "hill_alpha_left_tail": hill(-r, k2), "hill_alpha_right_tail": hill(r, k2),
    }


def dependence_block(r):
    out = {}
    for name, x in {"r": r, "abs_r": np.abs(r), "r2": r**2}.items():
        lb = acorr_ljungbox(x, lags=[5, 10, 22, 50])
        out[name] = {"acf_1_to_100": acf(x),
                     "ljung_box": {str(l): {"Q": float(lb.loc[l, "lb_stat"]), "p": float(lb.loc[l, "lb_pvalue"])}
                                   for l in [5, 10, 22, 50]}}
    out["r"]["robust_se_1_to_100"] = robust_acf_se(r)
    out["r"]["robust_portmanteau"] = {str(m): dict(zip(["Q", "p"], robust_q(r, m))) for m in [5, 10, 22, 50]}
    out["r"]["note"] = ("standard Ljung-Box assumes i.i.d. under H0 and over-rejects for uncorrelated "
                        "but conditionally heteroskedastic returns; robust portmanteau uses ARCH-robust s.e.")
    out["arch_lm"] = {}
    for lags in [5, 10, 22]:
        lm, lmp, f, fp = het_arch(r - r.mean(), nlags=lags)
        out["arch_lm"][str(lags)] = {"LM": lm, "p": lmp}
    out["iid_band_95"] = 1.96 / np.sqrt(r.size)
    return out


def stationarity_block(r, logp):
    res = {}
    series = {"r": (r, "c"), "abs_r": (np.abs(r), "c"), "log_close": (logp, "ct")}
    for name, (x, reg) in series.items():
        a = adfuller(x, regression=reg, autolag="AIC")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            k = kpss(x, regression=reg, nlags="auto")
            bounded = any("p-value" in str(i.message) for i in w)
        res[name] = {"regression": reg,
                     "adf": {"stat": a[0], "p": a[1], "lags": a[2], "nobs": a[3]},
                     "kpss": {"stat": k[0], "p": k[1], "lags": k[2], "p_at_table_bound": bounded}}
    return res


def leverage_block(r, rv5_target, seed):
    n = r.size
    ks = np.arange(1, 21)
    lev_sq = np.array([lagged_corr(r, k) for k in ks])
    lev_abs = np.array([lagged_corr(r, k, np.abs) for k in ks])
    rev_sq = np.array([float(np.corrcoef(r[k:], r[:-k] ** 2)[0, 1]) for k in ks])  # vol_t vs future returns
    # Block CI for lags 1 and 5 and for the 1..5 average, on aligned pair rows.
    pairs = np.column_stack([r[:-20]] + [r[k:n - 20 + k] ** 2 for k in range(1, 21)])

    def lev_stat(rows):
        x = rows[:, 0]
        return np.array([np.corrcoef(x, rows[:, k])[0, 1] for k in (1, 5)] +
                        [np.mean([np.corrcoef(x, rows[:, k])[0, 1] for k in range(1, 6)])])
    ci = block_ci(pairs, lev_stat, (20, 60), seed)
    # News impact: next-day r^2 and next-5-session realised variance by decile of r_t.
    valid = np.arange(n - 5)                     # RV5_target identity verified for p <= 2984
    x, nxt, rv = r[valid], r[valid + 1] ** 2, rv5_target[valid] ** 2
    edges = np.quantile(x, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 9)
    decile = {"edges": edges, "mean_r": [x[b == i].mean() for i in range(10)],
              "mean_next_r2": [nxt[b == i].mean() for i in range(10)],
              "mean_next_rv5_sq": [rv[b == i].mean() for i in range(10)], "n": [int((b == i).sum()) for i in range(10)]}
    # Sign asymmetry at matched magnitude: |r_t| above its median, negative vs positive.
    big = np.abs(x) > np.median(np.abs(x))
    rows = np.column_stack([x, rv, big])

    def asym(rws):
        neg = (rws[:, 2] == 1) & (rws[:, 0] < 0)
        pos = (rws[:, 2] == 1) & (rws[:, 0] > 0)
        return np.array([rws[neg, 1].mean() / rws[pos, 1].mean()])
    return {"lags": ks, "corr_r_t_r2_t+k": lev_sq, "corr_r_t_abs_t+k": lev_abs,
            "corr_r2_t_r_t+k_reverse": rev_sq,
            "block_95ci_lag1_lag5_avg1to5_r2": ci,
            "news_impact_deciles": decile,
            "large_move_ratio_rv5sq_after_neg_over_pos": float(asym(rows)[0]),
            "large_move_ratio_block_95ci": block_ci(rows, asym, (20, 60), seed + 7),
            "large_move_counts_neg_pos": [int((big & (x < 0)).sum()), int((big & (x > 0)).sum())],
            "sample_note": "positions 0..2984 (RV5_target identity verified); full-development descriptive"}


def memory_block(r, seed):
    a = np.abs(r)
    H, sizes, fl = dfa(a)
    rng = np.random.default_rng(seed)
    shuf_H, shuf_acf = [], []
    for _ in range(200):
        s = rng.permutation(a)
        shuf_H.append(hurst(s))
        shuf_acf.append(acf(s)[[0, 9, 49, 99]])
    synth = {}
    for label, (al, be) in {"persistence_0.98": (0.08, 0.90), "persistence_0.99": (0.06, 0.93)}.items():
        Hs, acfs, h252, h504 = [], [], [], []
        for rep in range(200):
            e, _ = gc.simulate_gjr(r.size, 0.02, al, 0.0, be, np.random.default_rng(seed + 1000 + rep))
            ae = np.abs(e)
            Hs.append(hurst(ae))
            acfs.append(acf(ae))
            h252 += [hurst(ae[i:i + 252]) for i in range(0, ae.size - 252 + 1, 252)]
            h504 += [hurst(ae[i:i + 504]) for i in range(0, ae.size - 504 + 1, 504)]
        acfs = np.array(acfs)
        synth[label] = {"alpha_beta": [al, be], "dfa_H_abs_mean": np.mean(Hs), "dfa_H_abs_q05_q95": np.quantile(Hs, [.05, .95]),
                        "acf_abs_mean_1_to_100": acfs.mean(0), "acf_abs_q05_1_to_100": np.quantile(acfs, .05, 0),
                        "acf_abs_q95_1_to_100": np.quantile(acfs, .95, 0),
                        "window_H_252_mean_q05_q95": [np.mean(h252), *np.quantile(h252, [.05, .95])],
                        "window_H_504_mean_q05_q95": [np.mean(h504), *np.quantile(h504, [.05, .95])]}
    ks = np.arange(1, MAX_LAG + 1)
    ac = acf(a)
    pos = ac > 0
    slope = np.polyfit(np.log(ks[pos]), np.log(ac[pos]), 1)[0]
    return {"dfa_H_abs_r": H, "dfa_sizes": sizes, "dfa_fluctuations": fl,
            "shuffled_H_q05_q50_q95": np.quantile(shuf_H, [.05, .5, .95]),
            "shuffled_acf_abs_lag1_10_50_100_q95": np.quantile(np.abs(shuf_acf), .95, 0),
            "acf_abs_loglog_slope_lags_1_100": slope,
            "synthetic_garch_contrast": synth,
            "note": ("synthetic GARCH parameters are illustrative literature-typical values, not estimated "
                     "from these data; Gaussian innovations; n matches the development sample")}


def physics_block(df, matched_mask, seed):
    m = df.loc[matched_mask].reset_index(drop=True)
    res = {"n_matched": len(m), "features": {}}
    train1 = m.index[m.pos <= TRAIN_END[1] - 5]          # fold-1 outer-training origins
    t_edges = np.quantile(m.RV22_past, [1 / 3, 2 / 3])
    terc = np.digitize(m.RV22_past, t_edges, right=True)  # lower groups include upper boundary
    res["rv22_tercile_edges_full_dev"] = t_edges
    res["tercile_counts"] = [int((terc == i).sum()) for i in range(3)]
    for f in PHYSICS:
        rows = m[[f, "RV22_past", "RV5_target"]].to_numpy()

        def sp(rw):
            return np.array([stats.spearmanr(rw[:, 0], rw[:, 1])[0], stats.spearmanr(rw[:, 0], rw[:, 2])[0]])
        rows_t = np.column_stack([m[f], terc])

        def tm(rw):
            return np.array([rw[rw[:, 1] == i, 0].mean() for i in range(3)])
        tr = m.loc[train1, [f, "RV22_past", "RV5_target"]].to_numpy()
        res["features"][f] = {
            "mean": m[f].mean(), "sd": m[f].std(ddof=1), "q05_q50_q95": m[f].quantile([.05, .5, .95]).to_numpy(),
            "spearman_with_rv22_past_and_rv5_target": sp(rows),
            "spearman_block_95ci": block_ci(rows, sp, FEATURE_BLOCKS, seed, reps=1000),
            "spearman_training_only_fold1": sp(tr),
            "tercile_means_low_mid_high": tm(rows_t),
            "tercile_block_95ci": block_ci(rows_t, tm, FEATURE_BLOCKS, seed + 3, reps=1000),
            "lag1_autocorr": float(np.corrcoef(m[f][:-1], m[f][1:])[0, 1]),
        }
    res["note"] = ("full-development descriptive on matched rows; tercile edges use all matched rows and are "
                   "NOT training-only; rolling windows overlap so effective sample sizes are ~n/window; "
                   "spearman_training_only_fold1 uses fold-1 outer-training origins only")
    return res


def main():
    digest = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    if digest != SHA:
        raise SystemExit(f"checksum mismatch: {digest}")
    df = pd.read_csv(SNAPSHOT, parse_dates=["Date"], float_precision="round_trip")
    df["pos"] = np.arange(len(df))
    r = df.r.to_numpy()
    assert np.isfinite(r).all() and len(r) == 2990
    matched = df.split.isin(["train", "val"]) & df[PHYSICS + ["r", "r_lag1", "r_lag2", "abs_r", "RV5_past",
                                                              "RV22_past", "sigma20", "M10", "RV5_target"]].notna().all(axis=1)
    assert matched.sum() == 2502 and df.pos[matched].iloc[0] == P0

    out = {"meta": {"snapshot_sha256": SHA, "seed": SEED, "bootstrap_reps": B, "return_blocks": RET_BLOCKS,
                    "feature_blocks": FEATURE_BLOCKS, "scope": "F1 descriptive; no forecasting or scoring",
                    "content": "aggregate statistics only; no dates or per-observation values",
                    "samples": {"D_full_development": [0, 2989],
                                **{f"T{k}_training_only_M": [P0, e] for k, e in TRAIN_END.items()}}}}
    out["distribution"] = {"D": distribution_block(r, "full-development descriptive", SEED)}
    for k, e in TRAIN_END.items():
        out["distribution"][f"T{k}"] = distribution_block(r[P0:e + 1], "training-only", SEED + k)
    out["dependence"] = {"D": dependence_block(r)}
    out["stationarity"] = {"D": stationarity_block(r, np.log(df.Close.to_numpy()))}
    out["leverage"] = leverage_block(r, df.RV5_target.to_numpy(), SEED + 50)
    out["memory"] = memory_block(r, SEED + 60)
    out["physics"] = physics_block(df, matched, SEED + 70)

    train = {}
    for k, e in TRAIN_END.items():
        x = r[P0:e + 1]
        lm = het_arch(x - x.mean(), nlags=5)
        lb = acorr_ljungbox(np.abs(x), lags=[22])
        train[f"T{k}"] = {"n": x.size, "ljung_box_abs_22": float(lb.lb_stat.iloc[0]), "arch_lm_5": lm[0],
                          "arch_lm_5_p": lm[1], "corr_r_t_r2_t+1": lagged_corr(x, 1),
                          "dfa_H_abs_r": hurst(np.abs(x)), "robust_q_r_10": robust_q(x, 10)}
    out["training_only_dependence"] = train
    OUT.write_text(json.dumps(to_plain(out), indent=1), encoding="utf-8")
    d = out["distribution"]["D"]
    print(f"D: n={d['n']} mean={d['mean']:.6f} sd={d['sd']:.6f} skew={d['skewness']:.3f} "
          f"exkurt={d['excess_kurtosis']:.3f} t-nu={d['student_t_fit']['nu']:.3f}")
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    warnings.simplefilter("ignore", category=FutureWarning)
    main()

"""Paired development inference for prespecified feature-matched contrasts."""
import numpy as np
import pandas as pd
from metrics import qlike_series
from scipy.stats import norm
from validate_physics_gains import HAC_LAGS, BLOCK_LENGTHS, BOOTSTRAP_REPS, SEED
from evaluate_xgboost_physics import (DEST, OUT, FEATURES, POSITIVE_FLOOR, TARGET, folds,
                                     load_matched_data, forecast_scores, verify_alignment)

RIDGE = ["E0 Conventional", "E1 All Hurst", "E1 Absolute Hurst", "E2 All PE",
         "E2 Absolute PE", "E4 All Diffusion", "E4 Raw Diffusion", "E3 Absolute Physics",
         "E5 Absolute + Raw", "E5 All Physics"]
METRICS = ["rmse", "mae", "qlike"]


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)]


def dm_test(d, max_lag, positions):
    # Zero entries in the centered score process denote unobserved origins.
    centered = np.zeros(positions[-1] - positions[0] + 1)
    centered[positions - positions[0]] = d - d.mean()
    total = centered @ centered
    for lag in range(1, max_lag + 1):
        total += 2 * (1 - lag / (max_lag + 1)) * (centered[lag:] @ centered[:-lag])
    if total <= 0:
        raise ValueError("Degenerate HAC variance")
    statistic = d.sum() / np.sqrt(total)
    return statistic, 2 * norm.sf(abs(statistic))


def block_means(loss, fold, length, positions):
    """Jointly sample contiguous within-fold blocks for all paired losses."""
    rng = np.random.default_rng(SEED)
    sums = np.zeros((BOOTSTRAP_REPS, loss.shape[1]))
    boundaries = np.flatnonzero((np.diff(fold) != 0) | (np.diff(positions) != 1)) + 1
    for subset in np.split(loss, boundaries):
        n = len(subset)
        width = min(length, n)
        prefix = np.vstack([np.zeros(loss.shape[1]), subset.cumsum(axis=0)])
        starts = rng.integers(n - width + 1, size=(BOOTSTRAP_REPS, int(np.ceil(n / width))))
        for j, start in enumerate(starts.T):
            take = min(width, n - j * width)
            sums += prefix[start + take] - prefix[start]
    return sums / len(loss)


def main():
    tuned = pd.read_csv(DEST / "predictions.csv", parse_dates=["Date"], float_precision="round_trip")
    ridge_files = ["physics_combined/physics", "diffusion_combined/diffusion"]
    ridge = pd.concat([pd.read_csv(OUT.parent / (p + "_walk_forward_predictions.csv"),
                                   parse_dates=["Date"]) for p in ridge_files])
    models, scores, floored = {}, [], []
    origins = pd.concat([s.assign(fold=f) for f, _, s, _, _ in folds(load_matched_data())],
                        ignore_index=True).rename(columns={TARGET: "actual"})
    positions = origins.session_position.to_numpy()
    for key, label in zip(FEATURES, RIDGE):
        x = tuned[tuned.model == key].reset_index(drop=True)
        r = ridge[ridge.model == label].drop_duplicates(["Date", "actual", "prediction", "fold"])
        r = r.sort_values("Date").reset_index(drop=True)
        verify_alignment(x, r)
        verify_alignment(x, origins)
        np.testing.assert_array_equal(x.actual, r.actual)
        for name, frame in [(key, x), ("R" + key[1:], r)]:
            error = frame.prediction - frame.actual
            models[name] = np.column_stack([error**2, abs(error), qlike_series(
                frame.actual, frame.prediction.clip(lower=POSITIVE_FLOOR))])
            scores.append(dict(model=name, features=key, **forecast_scores(frame.actual, frame.prediction)))
            floored.append(frame[frame.prediction < POSITIVE_FLOOR].assign(model=name))
    pd.DataFrame(scores).to_csv(DEST / "matched_scores.csv", index=False)
    pd.concat(floored).to_csv(DEST / "matched_floored.csv", index=False)
    tests, intervals = [], []
    for key in FEATURES:
        for ref in (["X1"] if key != "X1" else []) + ["R" + key[1:]]:
            a, b = models[key], models[ref]
            for i, metric in enumerate(METRICS):
                for lag in HAC_LAGS:
                    stat, p = dm_test(a[:, i] - b[:, i], lag, positions)
                    tests.append(dict(model=key, reference=ref, metric=metric, lag=lag, dm=stat, p=p))
            for length in BLOCK_LENGTHS:
                means = block_means(np.column_stack([a, b]), origins.fold.to_numpy(), length, positions)
                means[:, [0, 3]] = np.sqrt(means[:, [0, 3]])
                delta = means[:, :3] - means[:, 3:]
                for i, metric in enumerate(METRICS):
                    lo, hi = np.quantile(delta[:, i], [.025, .975])
                    intervals.append(dict(model=key, reference=ref, metric=metric, block=length, lower=lo, upper=hi))
    tests = pd.DataFrame(tests)
    assert len(tests) == 228 and tests.p.notna().all()
    tests["p_holm_global"] = holm(tests.p)
    tests.to_csv(DEST / "dm.csv", index=False)
    pd.DataFrame(intervals).to_csv(DEST / "bootstrap.csv", index=False)


if __name__ == "__main__":
    main()

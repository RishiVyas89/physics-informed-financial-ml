
"""Normalized permutation entropy and causal rolling estimation."""

import math
from collections import Counter

import numpy as np
import pandas as pd


def permutation_entropy(
    series,
    order=3,
    delay=1,
    normalize=True,
):
    """
    Calculate Bandt-Pompe permutation entropy.

    Parameters
    ----------
    series : array-like
        One-dimensional time series.
    order : int
        Embedding dimension.
    delay : int
        Time delay between embedded observations.
    normalize : bool
        Normalize entropy to the interval [0, 1].

    Returns
    -------
    float
        Permutation entropy.
    """

    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("order must be an integer >= 2")

    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("delay must be a positive integer")

    x = np.asarray(series, dtype=float)

    if x.ndim != 1:
        raise ValueError("series must be one-dimensional")

    if not np.all(np.isfinite(x)):
        raise ValueError("series contains NaN or infinite values")

    span = (order - 1) * delay + 1

    if len(x) < span:
        raise ValueError("Series is too short for embedding")

    # Construct time-delay embedding.
    embedded = np.lib.stride_tricks.sliding_window_view(
        x, span
    )[:, ::delay]

    # Stable sorting makes tie handling deterministic.
    patterns = np.argsort(
        embedded, axis=1, kind="stable"
    )

    counts = Counter(map(tuple, patterns))

    probabilities = np.asarray(
        list(counts.values()), dtype=float
    )

    probabilities /= probabilities.sum()

    entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    if normalize:
        entropy /= math.lgamma(order + 1)
        entropy = np.clip(entropy, 0.0, 1.0)

    return float(entropy)


def rolling_permutation_entropy(
    series,
    window=252,
    order=3,
    delay=1,
    lag=1,
):
    """
    Calculate rolling normalized permutation entropy.

    With lag=1, the feature at time t uses only
    observations from t-window through t-1.
    """

    if not isinstance(window, (int, np.integer)):
        raise ValueError("window must be an integer")

    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("order must be an integer >= 2")

    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("delay must be a positive integer")

    if window < (order - 1) * delay + 1:
        raise ValueError("Window is too short")

    if not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError("lag must be a positive integer")

    s = pd.Series(series, dtype=float)

    result = (
        s.shift(lag)
        .rolling(window=window, min_periods=window)
        .apply(
            lambda x: permutation_entropy(
                x,
                order=order,
                delay=delay,
                normalize=True,
            ),
            raw=True,
        )
    )

    result.name = f"pe_w{window}_m{order}_d{delay}_lag{lag}"

    return result


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    increasing = np.arange(10000, dtype=float)
    decreasing = increasing[::-1]
    constant = np.ones(10000)
    white_noise = rng.normal(size=10000)

    print("PERMUTATION ENTROPY - INITIAL SMOKE TEST")
    print("-" * 50)

    for name, data in [
        ("Increasing series", increasing),
        ("Decreasing series", decreasing),
        ("Constant series", constant),
        ("Gaussian white noise", white_noise),
    ]:
        pe = permutation_entropy(data, order=3)
        print(f"{name:25s}: {pe:.6f}")

    # Verify rolling-window alignment.
    s = pd.Series(white_noise[:1000])

    rolling_pe = rolling_permutation_entropy(
        s, window=252, order=3, delay=1, lag=1
    )

    expected = permutation_entropy(s.iloc[:252])

    assert rolling_pe.first_valid_index() == 252
    assert rolling_pe.notna().sum() == 748
    assert np.isclose(rolling_pe.iloc[252], expected)

    # Verify that changing present/future values cannot
    # change the feature calculated at time t.
    modified = s.copy()
    modified.iloc[500:] += 1000

    modified_pe = rolling_permutation_entropy(modified)

    np.testing.assert_allclose(
        rolling_pe.iloc[:501],
        modified_pe.iloc[:501],
        equal_nan=True,
    )

    print("-" * 50)
    print("First valid index:", rolling_pe.first_valid_index())
    print("Valid rolling values:", rolling_pe.notna().sum())
    print("Rolling alignment check: PASS")
    print("Future leakage check: PASS")


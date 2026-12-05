
"""Synthetic validation of permutation entropy."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from permutation_entropy import (
    permutation_entropy,
    rolling_permutation_entropy,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

N = 10000
SEED = 42
rng = np.random.default_rng(SEED)


def pe(x, order=3, delay=1):
    return permutation_entropy(
        x, order=order, delay=delay
    )


def ar1(phi, n=10000):
    """Stationary AR(1) with burn-in."""
    noise = rng.normal(size=n + 1000)
    x = np.zeros(n + 1000)

    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + noise[i]

    return x[1000:]


def logistic_map(r, n=10000):
    """Deterministic nonlinear dynamical system."""
    x = np.empty(n + 1000)
    x[0] = 0.123456789

    for i in range(1, len(x)):
        x[i] = r * x[i - 1] * (1 - x[i - 1])

    return x[1000:]


# ==================================================
# TEST 1: DIFFERENT DYNAMICAL SYSTEMS
# ==================================================

print("\nTEST 1: DYNAMICAL SYSTEMS")
print("=" * 65)

t = np.arange(N)
sine = np.sin(2 * np.pi * t / 50)
white = rng.normal(size=N)

systems = {
    "Monotonic": t,
    "Periodic sine": sine,
    "AR(1), phi=0.3": ar1(0.3),
    "AR(1), phi=0.6": ar1(0.6),
    "AR(1), phi=0.9": ar1(0.9),
    "AR(1), phi=-0.9": ar1(-0.9),
    "Logistic periodic": logistic_map(3.2),
    "Logistic chaotic": logistic_map(4.0),
    "Gaussian white noise": white,
}

rows = []

for name, x in systems.items():
    row = {"system": name}

    for m in [3, 4, 5]:
        row[f"PE_m{m}"] = pe(x, order=m)

    rows.append(row)

systems_df = pd.DataFrame(rows)

print(
    systems_df.to_string(
        index=False, float_format="%.6f"
    )
)

systems_df.to_csv(
    OUT / "pe_synthetic_systems.csv", index=False
)


# ==================================================
# TEST 2: AUTOCORRELATION SENSITIVITY
# ==================================================

print("\nTEST 2: AUTOCORRELATION SENSITIVITY")
print("=" * 65)

rows = []

for phi in [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9]:
    values = [
        pe(ar1(phi, n=5000), order=4)
        for _ in range(20)
    ]

    rows.append({
        "phi": phi,
        "mean_PE": np.mean(values),
        "std_PE": np.std(values, ddof=1),
    })

ar_df = pd.DataFrame(rows)

print(
    ar_df.to_string(
        index=False, float_format="%.6f"
    )
)

ar_df.to_csv(
    OUT / "pe_autocorrelation.csv", index=False
)


# ==================================================
# TEST 3: NOISE SENSITIVITY
# ==================================================

print("\nTEST 3: NOISE SENSITIVITY")
print("=" * 65)

rows = []

for sigma in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2]:
    values = []

    for _ in range(20):
        noisy_sine = sine + sigma * rng.normal(size=N)
        values.append(pe(noisy_sine, order=4))

    rows.append({
        "noise_sigma": sigma,
        "mean_PE": np.mean(values),
        "std_PE": np.std(values, ddof=1),
    })

noise_df = pd.DataFrame(rows)

print(
    noise_df.to_string(
        index=False, float_format="%.6f"
    )
)

noise_df.to_csv(
    OUT / "pe_noise_sensitivity.csv", index=False
)


# ==================================================
# TEST 4: FINITE-SAMPLE BIAS
# ==================================================

print("\nTEST 4: FINITE-SAMPLE BIAS")
print("=" * 65)

rows = []
REPS = 200

for window in [63, 126, 252, 504, 1008]:
    for m in [3, 4, 5, 6]:

        values = np.array([
            pe(rng.normal(size=window), order=m)
            for _ in range(REPS)
        ])

        patterns = math.factorial(m)
        embeddings = window - m + 1

        rows.append({
            "window": window,
            "order": m,
            "patterns": patterns,
            "embeddings": embeddings,
            "samples_per_pattern": embeddings / patterns,
            "mean_PE": values.mean(),
            "bias": values.mean() - 1,
            "std_PE": values.std(ddof=1),
            "rmse": np.sqrt(np.mean((values - 1) ** 2)),
            "q05": np.quantile(values, 0.05),
            "q95": np.quantile(values, 0.95),
        })

bias_df = pd.DataFrame(rows)

print(
    bias_df.to_string(
        index=False, float_format="%.6f"
    )
)

bias_df.to_csv(
    OUT / "pe_finite_sample_bias.csv", index=False
)


# ==================================================
# TEST 5: MATHEMATICAL AND CAUSAL VALIDATION
# ==================================================

print("\nTEST 5: MATHEMATICAL AND CAUSAL VALIDATION")
print("=" * 65)

# All six ordinal patterns equally represented.
# Construct all six ordinal patterns exactly once.
# All six ordinal patterns occur exactly once.
balanced = np.array([0, 1, 5, 4, 3, 7, 2, 6])

patterns = np.argsort(
    np.lib.stride_tricks.sliding_window_view(
        balanced, 3
    ),
    axis=1,
    kind="stable"
)

print("Ordinal patterns:")
print(patterns)

assert len(np.unique(patterns, axis=0)) == 6
assert np.isclose(pe(balanced, order=3), 1.0)

print("Balanced sequence entropy:", pe(balanced, order=3))
print("Exact balanced-pattern entropy: PASS")


# Invariance under strictly monotonic transformation.
x = rng.normal(size=1000)

assert np.isclose(
    pe(x, order=4),
    pe(5 * x + 10, order=4)
)

assert np.isclose(
    pe(x, order=4),
    pe(np.exp(x), order=4)
)

assert np.isclose(
    pe(x, order=4),
    pe(-x, order=4)
)

print("Monotonic transformation invariance: PASS")


# Non-unit embedding delay.
assert np.isclose(
    pe([0, 100, 1, 100, 2], order=3, delay=2),
    0.0
)

print("Non-unit embedding delay: PASS")


# Entropy bounds and deterministic tie handling.
for x in systems.values():
    for m in [3, 4, 5, 6]:
        value = pe(x, order=m)
        assert 0 <= value <= 1

assert np.isclose(pe(np.ones(1000)), 0)

print("Entropy bounds and constant-series ties: PASS")


# Invalid inputs must be rejected.
invalid_cases = [
    ([1, 2], 3, 1),
    ([1, np.nan, 3], 3, 1),
    ([1, np.inf, 3], 3, 1),
    ([1, 2, 3], 1, 1),
    ([1, 2, 3], 3, 0),
]

for x, m, d in invalid_cases:
    try:
        pe(x, order=m, delay=d)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid input accepted")

print("Invalid-input rejection: PASS")


# Stronger past-only rolling validation.
s = pd.Series(rng.normal(size=1000))

for window in [126, 252, 504]:
    for m in [3, 4]:
        for delay in [1, 2]:

            original = rolling_permutation_entropy(
                s, window=window, order=m,
                delay=delay, lag=1
            )

            assert original.first_valid_index() == window

            for idx in [window, 750, 999]:
                expected = pe(
                    s.iloc[idx-window:idx],
                    order=m,
                    delay=delay
                )

                assert np.isclose(
                    original.iloc[idx], expected
                )

            # Replace present and future observations.
            altered = s.copy()
            altered.iloc[750:] = rng.normal(
                loc=100, scale=50, size=250
            )

            modified = rolling_permutation_entropy(
                altered, window=window, order=m,
                delay=delay, lag=1
            )

            np.testing.assert_allclose(
                original.iloc[:751],
                modified.iloc[:751],
                equal_nan=True
            )

print("Rolling-window alignment: PASS")
print("Present/future perturbation test: PASS")

print("\nValidation completed.")
print("Results saved to:", OUT)

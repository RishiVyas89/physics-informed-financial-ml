
"""Synthetic validation of diffusion scaling estimators."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.linalg import toeplitz, cholesky

from diffusion_scaling import (
    mean_squared_displacement,
    diffusion_exponent,
    rolling_diffusion_exponent,
)


ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

SCALES = (2, 4, 8, 16, 32)

H_VALUES = [0.25, 0.35, 0.50, 0.65, 0.75]

REPS = 200


def fgn_cholesky(n, H):
    """
    Construct the covariance factor of stationary
    fractional Gaussian noise.

    Covariance:
    gamma(k) = 0.5 * (
        |k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H)
    )
    """

    if not 0 < H < 1:
        raise ValueError("H must lie in (0, 1).")

    k = np.arange(n, dtype=float)

    gamma = 0.5 * (
        np.abs(k + 1) ** (2 * H)
        - 2 * np.abs(k) ** (2 * H)
        + np.abs(k - 1) ** (2 * H)
    )

    covariance = toeplitz(gamma)

    return cholesky(
        covariance,
        lower=True,
        check_finite=True,
    )


def summarize(values, expected):

    values = np.asarray(values)

    return {
        "expected_alpha": expected,
        "mean_alpha": values.mean(),
        "bias": values.mean() - expected,
        "std_alpha": values.std(ddof=1),
        "rmse": np.sqrt(
            np.mean((values - expected) ** 2)
        ),
        "q05": np.quantile(values, 0.05),
        "q95": np.quantile(values, 0.95),
    }


# ==================================================
# TEST 1: NORMAL AND ANOMALOUS DIFFUSION
# ==================================================

print("=" * 75)
print("TEST 1: NORMAL AND ANOMALOUS DIFFUSION")
print("=" * 75)

N = 2048

rows = []
msd_curves = {}

for H in H_VALUES:

    factor = fgn_cholesky(N, H)

    # Independent Gaussian realizations.
    simulations = (
        factor @ rng.normal(size=(N, REPS))
    )

    raw_values = []
    centered_values = []
    msd_values = []

    for i in range(REPS):

        increments = simulations[:, i]

        raw_values.append(
            diffusion_exponent(
                increments,
                scales=SCALES,
                centered=False,
            )
        )

        centered_values.append(
            diffusion_exponent(
                increments,
                scales=SCALES,
                centered=True,
            )
        )

        msd_values.append(
            mean_squared_displacement(
                increments,
                scales=SCALES,
                centered=False,
            )
        )

    expected = 2 * H

    for variant, values in [
        ("raw", raw_values),
        ("centered", centered_values),
    ]:

        rows.append({
            "H": H,
            "variant": variant,
            "window": N,
            "repetitions": REPS,
            **summarize(values, expected),
        })

    msd_curves[H] = np.mean(
        msd_values, axis=0
    )


systems_df = pd.DataFrame(rows)

print(
    systems_df.to_string(
        index=False,
        float_format="%.6f",
    )
)

systems_df.to_csv(
    TABLE_DIR / "diffusion_synthetic_systems.csv",
    index=False,
)


# ==================================================
# TEST 2: DRIFT SENSITIVITY
# ==================================================

print("\n" + "=" * 75)
print("TEST 2: DRIFT SENSITIVITY")
print("=" * 75)

rows = []

# Common random samples allow paired comparisons
# across different drift levels.
noise = rng.normal(size=(4096, REPS))

for drift in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:

    raw_values = []
    centered_values = []

    for i in range(REPS):

        increments = noise[:, i] + drift

        raw_values.append(
            diffusion_exponent(
                increments,
                scales=SCALES,
                centered=False,
            )
        )

        centered_values.append(
            diffusion_exponent(
                increments,
                scales=SCALES,
                centered=True,
            )
        )

    scales_array = np.asarray(
        SCALES, dtype=float
    )

    theoretical_msd = (
        scales_array
        + drift ** 2 * scales_array ** 2
    )

    theoretical_raw_alpha = np.polyfit(
        np.log(scales_array),
        np.log(theoretical_msd),
        1,
    )[0]

    rows.append({
        "drift": drift,
        "theoretical_raw_alpha":
            theoretical_raw_alpha,
        "raw_mean_alpha": np.mean(raw_values),
        "raw_std_alpha":
            np.std(raw_values, ddof=1),
        "centered_mean_alpha":
            np.mean(centered_values),
        "centered_std_alpha":
            np.std(centered_values, ddof=1),
    })


drift_df = pd.DataFrame(rows)

print(
    drift_df.to_string(
        index=False,
        float_format="%.6f",
    )
)

drift_df.to_csv(
    TABLE_DIR / "diffusion_drift_sensitivity.csv",
    index=False,
)


# ==================================================
# TEST 3: FINITE-SAMPLE BIAS
# ==================================================

print("\n" + "=" * 75)
print("TEST 3: FINITE-SAMPLE BIAS")
print("=" * 75)

rows = []

for window in [63, 126, 252, 504, 1008]:

    for H in [0.25, 0.50, 0.75]:

        factor = fgn_cholesky(window, H)

        simulations = (
            factor
            @ rng.normal(size=(window, REPS))
        )

        for centered in [False, True]:

            values = [
                diffusion_exponent(
                    simulations[:, i],
                    scales=SCALES,
                    centered=centered,
                )
                for i in range(REPS)
            ]

            rows.append({
                "window": window,
                "H": H,
                "variant":
                    "centered" if centered else "raw",
                "repetitions": REPS,
                **summarize(values, 2 * H),
            })


bias_df = pd.DataFrame(rows)

print(
    bias_df.to_string(
        index=False,
        float_format="%.6f",
    )
)

bias_df.to_csv(
    TABLE_DIR / "diffusion_finite_sample_bias.csv",
    index=False,
)


# ==================================================
# TEST 4: SCALE SELECTION
# ==================================================

print("\n" + "=" * 75)
print("TEST 4: SCALE SELECTION")
print("=" * 75)

scale_grids = {
    "short": (1, 2, 4, 8, 16),
    "medium": (2, 4, 8, 16, 32),
    "long": (4, 8, 16, 32, 64),
}

rows = []

for window in [252, 504]:

    for H in [0.25, 0.50, 0.75]:

        factor = fgn_cholesky(window, H)

        simulations = (
            factor
            @ rng.normal(size=(window, REPS))
        )

        # Use identical realizations for all grids.
        for grid_name, scales in scale_grids.items():

            for centered in [False, True]:

                values = [
                    diffusion_exponent(
                        simulations[:, i],
                        scales=scales,
                        centered=centered,
                    )
                    for i in range(REPS)
                ]

                rows.append({
                    "window": window,
                    "H": H,
                    "scale_grid": grid_name,
                    "min_scale": min(scales),
                    "max_scale": max(scales),
                    "variant":
                        "centered" if centered else "raw",
                    **summarize(values, 2 * H),
                })


scale_df = pd.DataFrame(rows)

print(
    scale_df[
        [
            "window",
            "H",
            "scale_grid",
            "variant",
            "mean_alpha",
            "bias",
            "std_alpha",
            "rmse",
        ]
    ].to_string(
        index=False,
        float_format="%.6f",
    )
)

scale_df.to_csv(
    TABLE_DIR / "diffusion_scale_selection.csv",
    index=False,
)


# ==================================================
# TEST 5: MATHEMATICAL VALIDATION
# ==================================================

print("\n" + "=" * 75)
print("TEST 5: MATHEMATICAL AND CAUSAL VALIDATION")
print("=" * 75)

# Exact ballistic scaling.
ballistic = np.ones(1000)

np.testing.assert_allclose(
    mean_squared_displacement(
        ballistic, SCALES
    ),
    np.asarray(SCALES, dtype=float) ** 2,
)

assert np.isclose(
    diffusion_exponent(ballistic),
    2.0,
)

print("Exact ballistic MSD: PASS")


# Direct calculation of overlapping displacements.
x = rng.normal(size=1000)

for centered in [False, True]:

    expected = []

    for tau in SCALES:

        displacements = np.array([
            x[i:i + tau].sum()
            for i in range(len(x) - tau + 1)
        ])

        if centered:
            displacements -= displacements.mean()

        expected.append(
            np.mean(displacements ** 2)
        )

    np.testing.assert_allclose(
        mean_squared_displacement(
            x,
            SCALES,
            centered=centered,
        ),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )

print("Direct displacement calculation: PASS")


# Multiplicative amplitude invariance.
for centered in [False, True]:

    original = diffusion_exponent(
        x, centered=centered
    )

    for amplitude in [0.01, 10, -3]:

        transformed = diffusion_exponent(
            amplitude * x,
            centered=centered,
        )

        assert np.isclose(
            original, transformed
        )

print("Amplitude invariance: PASS")


# Centered MSD is invariant to constant drift.
original = diffusion_exponent(
    x, centered=True
)

for drift in [-2, -0.5, 0.5, 2]:

    transformed = diffusion_exponent(
        x + drift,
        centered=True,
    )

    assert np.isclose(
        original, transformed
    )

print("Centered drift invariance: PASS")


# Invalid inputs.
invalid_cases = [
    ([1, 2], SCALES, False),
    ([1, np.nan, 3, 4], (1, 2, 3), False),
    (np.zeros(100), SCALES, False),
    (np.ones(100), (1, 1, 2), False),
    (np.ones(100), (1, 2.5, 4), False),
    (np.ones(100), (1, 2, 100), False),
    (np.ones(100), SCALES, True),
]

for increments, scales, centered in invalid_cases:

    try:
        diffusion_exponent(
            increments,
            scales=scales,
            centered=centered,
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Invalid input accepted"
        )

print("Invalid-input rejection: PASS")


# Rolling-window and leakage checks.
s = pd.Series(rng.normal(size=1000))

for window in [126, 252, 504]:

    for centered in [False, True]:

        original = rolling_diffusion_exponent(
            s,
            window=window,
            scales=SCALES,
            centered=centered,
            lag=1,
        )

        assert (
            original.first_valid_index() == window
        )

        for idx in [window, 750, 999]:

            expected = diffusion_exponent(
                s.iloc[idx-window:idx],
                scales=SCALES,
                centered=centered,
            )

            assert np.isclose(
                original.iloc[idx],
                expected,
            )

        altered = s.copy()

        altered.iloc[750:] = rng.normal(
            loc=100,
            scale=50,
            size=250,
        )

        modified = rolling_diffusion_exponent(
            altered,
            window=window,
            scales=SCALES,
            centered=centered,
            lag=1,
        )

        np.testing.assert_allclose(
            original.iloc[:751],
            modified.iloc[:751],
            equal_nan=True,
        )

print("Rolling-window alignment: PASS")
print("Present/future perturbation test: PASS")


# ==================================================
# EXPORT FIGURES
# ==================================================

# Figure 1: MSD scaling curves.
fig, ax = plt.subplots(figsize=(9, 6))

for H, msd in msd_curves.items():

    ax.loglog(
        SCALES,
        msd,
        marker="o",
        label=f"H={H:.2f}, expected alpha={2*H:.2f}",
    )

ax.set_xlabel("Displacement scale")
ax.set_ylabel("Ensemble-averaged MSD")
ax.set_title("Synthetic Normal and Anomalous Diffusion")
ax.grid(True, which="both", alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG_DIR / "diffusion_synthetic_scaling.png",
    dpi=200,
)

plt.close(fig)


# Figure 2: Drift sensitivity.
fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    drift_df["drift"],
    drift_df["raw_mean_alpha"],
    marker="o",
    label="Raw MSD",
)

ax.plot(
    drift_df["drift"],
    drift_df["centered_mean_alpha"],
    marker="s",
    label="Centered MSD",
)

ax.plot(
    drift_df["drift"],
    drift_df["theoretical_raw_alpha"],
    linestyle="--",
    label="Theoretical raw scaling",
)

ax.axhline(
    1,
    linestyle=":",
    label="Normal diffusion",
)

ax.set_xlabel("Constant drift per observation")
ax.set_ylabel("Estimated diffusion exponent")
ax.set_title("Sensitivity to Systematic Drift")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG_DIR / "diffusion_drift_sensitivity.png",
    dpi=200,
)

plt.close(fig)


# Figure 3: Finite-sample RMSE.
fig, ax = plt.subplots(figsize=(10, 6))

for H in [0.25, 0.50, 0.75]:

    for variant in ["raw", "centered"]:

        subset = bias_df.loc[
            bias_df["H"].eq(H)
            & bias_df["variant"].eq(variant)
        ]

        ax.plot(
            subset["window"],
            subset["rmse"],
            marker="o",
            linestyle=(
                "-" if variant == "raw" else "--"
            ),
            label=f"H={H}, {variant}",
        )

ax.set_xlabel("Window length")
ax.set_ylabel("Exponent estimation RMSE")
ax.set_title("Finite-Sample Diffusion Scaling Error")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG_DIR / "diffusion_finite_sample_rmse.png",
    dpi=200,
)

plt.close(fig)


print("\n" + "=" * 75)
print("SYNTHETIC VALIDATION COMPLETED")
print("=" * 75)

print("Tables saved to:", TABLE_DIR)
print("Figures saved to:", FIG_DIR)
print("Financial data accessed: 0")
print("All mathematical and causal checks: PASS")

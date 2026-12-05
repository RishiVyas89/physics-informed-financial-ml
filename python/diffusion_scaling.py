
"""Diffusion scaling estimation using mean squared displacement."""

import numpy as np
import pandas as pd


def mean_squared_displacement(
    increments,
    scales,
    centered=False,
):
    """
    Estimate displacement scaling from a series of increments.

    Parameters
    ----------
    increments : array-like
        One-dimensional increments, e.g. daily log returns.

    scales : array-like
        Integer displacement horizons.

    centered : bool
        Remove mean displacement at each scale.

    Returns
    -------
    np.ndarray
        Mean squared displacement for each scale.
    """

    x = np.asarray(increments, dtype=float)
    raw_scales = np.asarray(scales, dtype=float)

    if x.ndim != 1 or len(x) < 3:
        raise ValueError(
            "A one-dimensional increment series is required."
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "Increments contain invalid values."
        )

    if (
        raw_scales.ndim != 1
        or len(raw_scales) < 3
        or not np.isfinite(raw_scales).all()
        or not np.equal(
            raw_scales, np.floor(raw_scales)
        ).all()
    ):
        raise ValueError(
            "At least three integer scales are required."
        )

    scales = raw_scales.astype(int)

    if (
        (scales < 1).any()
        or (scales >= len(x)).any()
        or (np.diff(scales) <= 0).any()
    ):
        raise ValueError(
            "Scales must be increasing, unique and "
            "smaller than the increment series."
        )

    # Reconstruct position trajectory.
    position = np.concatenate(
        ([0.0], np.cumsum(x))
    )

    msd = []

    for tau in scales:

        displacement = (
            position[tau:] - position[:-tau]
        )

        if centered:
            displacement = (
                displacement - displacement.mean()
            )

        msd.append(
            np.mean(displacement ** 2)
        )

    return np.asarray(msd)


def diffusion_exponent(
    increments,
    scales=(2, 4, 8, 16, 32),
    centered=False,
    return_details=False,
):
    """
    Estimate alpha in:

        MSD(tau) = C * tau ** alpha

    using ordinary least squares in log-log space.
    """

    scales = np.asarray(scales, dtype=float)

    msd = mean_squared_displacement(
        increments,
        scales,
        centered=centered,
    )

    if not np.isfinite(msd).all():
        raise ValueError("Invalid MSD values.")

    if (msd <= 0).any():
        raise ValueError(
            "MSD must be positive at every scale."
        )

    log_scales = np.log(scales)
    log_msd = np.log(msd)

    alpha, intercept = np.polyfit(
        log_scales,
        log_msd,
        deg=1,
    )

    fitted = (
        alpha * log_scales + intercept
    )

    residual_ss = np.sum(
        (log_msd - fitted) ** 2
    )

    total_ss = np.sum(
        (log_msd - log_msd.mean()) ** 2
    )

    r_squared = (
        1 - residual_ss / total_ss
        if total_ss > 0
        else np.nan
    )

    if return_details:

        return {
            "alpha": float(alpha),
            "intercept": float(intercept),
            "C": float(np.exp(intercept)),
            "r_squared": float(r_squared),
            "scales": scales,
            "msd": msd,
        }

    return float(alpha)


def rolling_diffusion_exponent(
    series,
    window=252,
    scales=(2, 4, 8, 16, 32),
    centered=False,
    lag=1,
):
    """
    Estimate rolling diffusion scaling.

    With lag=1, the estimate at t uses increments
    from t-window through t-1.
    """

    if (
        not isinstance(window, (int, np.integer))
        or window < 4
    ):
        raise ValueError("Invalid rolling window.")

    if (
        not isinstance(lag, (int, np.integer))
        or lag < 1
    ):
        raise ValueError("Lag must be positive.")

    scales = np.asarray(scales, dtype=float)

    if (
        scales.ndim != 1
        or len(scales) < 3
        or not np.isfinite(scales).all()
        or not np.equal(scales, np.floor(scales)).all()
        or (scales < 1).any()
        or (np.diff(scales) <= 0).any()
        or scales.max() >= window
    ):
        raise ValueError("Invalid rolling scales.")

    s = pd.Series(series, dtype=float)

    result = (
        s.shift(lag)
        .rolling(
            window=window,
            min_periods=window,
        )
        .apply(
            lambda x: diffusion_exponent(
                x,
                scales=scales,
                centered=centered,
            ),
            raw=True,
        )
    )

    variant = "centered" if centered else "raw"

    result.name = (
        f"diffusion_{variant}_w{window}_lag{lag}"
    )

    return result


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    scales = (2, 4, 8, 16, 32)

    print("=" * 65)
    print("DIFFUSION SCALING - INITIAL SMOKE TEST")
    print("=" * 65)

    # 1. Brownian motion.
    brownian = rng.normal(size=100000)

    result = diffusion_exponent(
        brownian,
        scales=scales,
        return_details=True,
    )

    print("\nNormal diffusion:")
    print(f"Alpha: {result['alpha']:.6f}")
    print(f"R-squared: {result['r_squared']:.6f}")

    assert abs(result["alpha"] - 1) < 0.05


    # 2. Constant velocity / ballistic motion.
    ballistic = np.ones(10000)

    alpha = diffusion_exponent(
        ballistic,
        scales=scales,
    )

    print("\nBallistic motion:")
    print(f"Alpha: {alpha:.6f}")

    assert np.isclose(alpha, 2.0)


    # 3. Brownian motion with constant drift.
    drifted = brownian + 0.5

    alpha_raw = diffusion_exponent(
        drifted,
        scales=scales,
        centered=False,
    )

    alpha_centered = diffusion_exponent(
        drifted,
        scales=scales,
        centered=True,
    )

    print("\nBrownian motion with drift:")
    print(f"Raw alpha: {alpha_raw:.6f}")
    print(f"Centered alpha: {alpha_centered:.6f}")

    assert alpha_raw > alpha_centered
    assert abs(alpha_centered - 1) < 0.05


    # 4. Rolling-window alignment.
    s = pd.Series(brownian[:1000])

    rolling = rolling_diffusion_exponent(
        s,
        window=252,
        scales=scales,
        lag=1,
    )

    expected = diffusion_exponent(
        s.iloc[:252],
        scales=scales,
    )

    assert rolling.first_valid_index() == 252
    assert rolling.notna().sum() == 748
    assert np.isclose(rolling.iloc[252], expected)

    print("\nRolling alignment: PASS")
    print("First valid index:", rolling.first_valid_index())
    print("Valid rolling values:", rolling.notna().sum())


    # 5. Present/future leakage check.
    altered = s.copy()
    altered.iloc[500:] += 100

    altered_rolling = rolling_diffusion_exponent(
        altered,
        window=252,
        scales=scales,
        lag=1,
    )

    np.testing.assert_allclose(
        rolling.iloc[:501],
        altered_rolling.iloc[:501],
        equal_nan=True,
    )

    print("Present/future leakage check: PASS")

    print("\nAll initial smoke tests: PASS")


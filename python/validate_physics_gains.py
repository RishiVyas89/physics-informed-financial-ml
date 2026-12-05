
"""Statistical analysis of development-stage physics forecasting gains."""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]

OUT = (
    ROOT / "results" / "tables"
    / "physics_combined"
)

DATA_FILE = (
    OUT / "physics_walk_forward_predictions.csv"
)

BASELINE = "E0 Conventional"

MODELS = [
    "E1 Absolute Hurst",
    "E2 Absolute PE",
    "E3 Absolute Physics",
]

HORIZON = 5

HAC_LAGS = [4, 10, 20, 40]

BLOCK_LENGTHS = [5, 20, 60]

BOOTSTRAP_REPS = 5000
SEED = 42


def rmse(error):
    return np.sqrt(np.mean(error ** 2))


def mae(error):
    return np.mean(np.abs(error))


def dm_test(loss_difference, max_lag):
    """Two-sided asymptotic DM test with Bartlett HAC."""

    d = np.asarray(loss_difference, dtype=float)
    n = len(d)

    mean_d = d.mean()
    centered = d - mean_d

    long_run_variance = np.dot(
        centered, centered
    ) / n

    for lag in range(1, max_lag + 1):

        covariance = np.dot(
            centered[lag:],
            centered[:-lag]
        ) / n

        weight = 1 - lag / (max_lag + 1)

        long_run_variance += (
            2 * weight * covariance
        )

    if long_run_variance <= 0:
        return np.nan, np.nan

    standard_error = np.sqrt(
        long_run_variance / n
    )

    statistic = mean_d / standard_error

    p_value = 2 * norm.sf(
        abs(statistic)
    )

    return statistic, p_value


def block_bootstrap(
    base_error,
    model_error,
    block_length,
    folds,
    reps=BOOTSTRAP_REPS,
):

    rng = np.random.default_rng(SEED)

    rmse_changes = []
    mae_changes = []

    fold_indices = [
        np.flatnonzero(folds == fold)
        for fold in np.unique(folds)
    ]

    for _ in range(reps):

        sampled_indices = []

        # Resample within each scoring fold.
        # Preserve paired forecast observations.
        for indices in fold_indices:

            n = len(indices)

            blocks = int(
                np.ceil(n / block_length)
            )

            starts = rng.integers(
                0,
                n - block_length + 1,
                size=blocks,
            )

            local_indices = (
                starts[:, None]
                + np.arange(block_length)
            ).ravel()[:n]

            sampled_indices.extend(
                indices[local_indices]
            )

        idx = np.asarray(sampled_indices)

        eb = base_error[idx]
        em = model_error[idx]

        rmse_changes.append(
            100 * (rmse(em) / rmse(eb) - 1)
        )

        mae_changes.append(
            100 * (mae(em) / mae(eb) - 1)
        )

    rmse_ci = np.quantile(
        rmse_changes, [0.025, 0.975]
    )

    mae_ci = np.quantile(
        mae_changes, [0.025, 0.975]
    )

    return {
        "rmse_ci_lower": rmse_ci[0],
        "rmse_ci_upper": rmse_ci[1],
        "mae_ci_lower": mae_ci[0],
        "mae_ci_upper": mae_ci[1],
        "bootstrap_fraction_rmse_improved":
            np.mean(np.array(rmse_changes) < 0),
    }


def main():

    df = pd.read_csv(
        DATA_FILE, parse_dates=["Date"]
    )

    assert df["Date"].max() <= pd.Timestamp(
        "2023-03-21"
    )

    base = (
        df.loc[df["model"].eq(BASELINE)]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(base) == 1008
    assert base["Date"].is_unique

    actual = base["actual"].to_numpy()
    base_error = (
        base["prediction"].to_numpy() - actual
    )

    folds = base["fold"].to_numpy()

    dm_rows = []
    bootstrap_rows = []
    tail_rows = []

    print("=" * 75)
    print("STATISTICAL VALIDATION OF PHYSICS GAINS")
    print("=" * 75)

    print("Forecast dates:", len(base))
    print("Original test rows used: 0")

    for name in MODELS:

        model = (
            df.loc[df["model"].eq(name)]
            .sort_values("Date")
            .reset_index(drop=True)
        )

        pd.testing.assert_series_equal(
            base["Date"], model["Date"]
        )

        pd.testing.assert_series_equal(
            base["fold"], model["fold"]
        )

        np.testing.assert_allclose(
            actual, model["actual"].to_numpy()
        )

        model_error = (
            model["prediction"].to_numpy()
            - actual
        )

        mse_diff = (
            model_error ** 2
            - base_error ** 2
        )

        mae_diff = (
            np.abs(model_error)
            - np.abs(base_error)
        )

        print("\n" + "-" * 75)
        print(name)
        print("-" * 75)

        print(
            "RMSE change:",
            f"{100 * (rmse(model_error) / rmse(base_error) - 1):+.4f}%"
        )

        print(
            "MAE change:",
            f"{100 * (mae(model_error) / mae(base_error) - 1):+.4f}%"
        )

        # ======================================
        # 1. Diebold-Mariano tests
        # ======================================

        for lag in HAC_LAGS:

            for loss_name, difference in [
                ("MSE", mse_diff),
                ("MAE", mae_diff),
            ]:

                statistic, p_value = dm_test(
                    difference, lag
                )

                dm_rows.append({
                    "model": name,
                    "loss": loss_name,
                    "hac_lag": lag,
                    "mean_loss_difference":
                        difference.mean(),
                    "dm_statistic": statistic,
                    "p_value": p_value,
                })

                print(
                    f"DM {loss_name} | "
                    f"lag={lag:2d} | "
                    f"stat={statistic:+.4f} | "
                    f"p={p_value:.4f}"
                )

        # ======================================
        # 2. Paired block bootstrap
        # ======================================

        for block in BLOCK_LENGTHS:

            result = block_bootstrap(
                base_error,
                model_error,
                block,
                folds,
            )

            bootstrap_rows.append({
                "model": name,
                "block_length": block,
                "repetitions": BOOTSTRAP_REPS,
                **result,
            })

            print(
                f"Bootstrap block={block:2d} | "
                f"RMSE CI=["
                f"{result['rmse_ci_lower']:+.3f}%, "
                f"{result['rmse_ci_upper']:+.3f}%]"
            )

        # ======================================
        # 3. Forecast error tail analysis
        # ======================================

        for q in [0.50, 0.90, 0.95, 0.99, 1.0]:

            baseline_quantile = np.quantile(
                np.abs(base_error), q
            )

            model_quantile = np.quantile(
                np.abs(model_error), q
            )

            tail_rows.append({
                "model": name,
                "quantile": q,
                "baseline_absolute_error":
                    baseline_quantile,
                "model_absolute_error":
                    model_quantile,
                "change_pct":
                    100 * (
                        model_quantile
                        / baseline_quantile - 1
                    ),
            })

    dm_df = pd.DataFrame(dm_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    tails_df = pd.DataFrame(tail_rows)

    dm_df.to_csv(
        OUT / "physics_dm_tests_dev.csv",
        index=False,
    )

    bootstrap_df.to_csv(
        OUT / "physics_bootstrap_dev.csv",
        index=False,
    )

    tails_df.to_csv(
        OUT / "physics_error_tails_dev.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("ABSOLUTE PHYSICS ERROR TAIL ANALYSIS")
    print("=" * 75)

    print(
        tails_df.loc[
            tails_df["model"].eq(
                "E3 Absolute Physics"
            )
        ].to_string(
            index=False,
            float_format="%.6f",
        )
    )

    print("\n" + "=" * 75)
    print("BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 75)

    print(
        bootstrap_df.to_string(
            index=False,
            float_format="%.6f",
        )
    )

    print("\nPaired forecast alignment: PASS")
    print("Test-period exclusion: PASS")
    print("Results saved to:", OUT)


if __name__ == "__main__":
    main()

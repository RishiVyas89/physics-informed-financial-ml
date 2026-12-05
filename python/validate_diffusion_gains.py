
"""Statistical validation of incremental diffusion forecasting gains."""

from pathlib import Path

import numpy as np
import pandas as pd

from validate_physics_gains import (
    dm_test,
    block_bootstrap,
    rmse,
    mae,
)


ROOT = Path(__file__).resolve().parents[1]

OUT = (
    ROOT / "results" / "tables"
    / "diffusion_combined"
)

DATA_FILE = (
    OUT / "diffusion_walk_forward_predictions.csv"
)

HAC_LAGS = [4, 10, 20, 40]
BLOCK_LENGTHS = [5, 20, 60]

BOOTSTRAP_REPS = 5000


COMPARISONS = {
    "E0 Conventional": [
        "E4 Raw Diffusion",
        "E4 Centered Diffusion",
        "E4 All Diffusion",
        "E5 Absolute + Raw",
        "E5 Absolute + Centered",
    ],

    "E3 Absolute Physics": [
        "E5 Absolute + Raw",
        "E5 Absolute + Centered",
        "E5 Absolute + Diffusion",
    ],
}


def get_model(df, name):

    model = (
        df.loc[df["model"].eq(name)]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(model) == 1008
    assert model["Date"].is_unique

    assert np.isfinite(
        model[["actual", "prediction"]]
        .to_numpy()
    ).all()

    return model


def main():

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
    )

    assert df["Date"].max() <= pd.Timestamp(
        "2023-03-21"
    )

    dm_rows = []
    bootstrap_rows = []
    tail_rows = []
    summary_rows = []

    print("=" * 75)
    print("STATISTICAL VALIDATION OF DIFFUSION GAINS")
    print("=" * 75)

    print("Forecast dates per comparison: 1008")
    print("Original test rows used: 0")

    for reference, models in COMPARISONS.items():

        base = get_model(df, reference)

        actual = base["actual"].to_numpy()

        base_error = (
            base["prediction"].to_numpy()
            - actual
        )

        folds = base["fold"].to_numpy()

        for name in models:

            model = get_model(df, name)

            pd.testing.assert_series_equal(
                base["Date"],
                model["Date"],
            )

            pd.testing.assert_series_equal(
                base["fold"],
                model["fold"],
            )

            np.testing.assert_allclose(
                actual,
                model["actual"].to_numpy(),
                rtol=0,
                atol=1e-12,
            )

            model_error = (
                model["prediction"].to_numpy()
                - actual
            )

            rmse_change = 100 * (
                rmse(model_error)
                / rmse(base_error) - 1
            )

            mae_change = 100 * (
                mae(model_error)
                / mae(base_error) - 1
            )

            print("\n" + "-" * 75)
            print(f"Reference: {reference}")
            print(f"Candidate: {name}")

            print(
                f"RMSE change: {rmse_change:+.4f}%"
            )

            print(
                f"MAE change: {mae_change:+.4f}%"
            )

            mse_diff = (
                model_error ** 2
                - base_error ** 2
            )

            mae_diff = (
                np.abs(model_error)
                - np.abs(base_error)
            )

            # ==================================
            # Paired Diebold-Mariano tests
            # ==================================

            for lag in HAC_LAGS:

                for loss_name, difference in [
                    ("MSE", mse_diff),
                    ("MAE", mae_diff),
                ]:

                    statistic, p_value = dm_test(
                        difference,
                        lag,
                    )

                    dm_rows.append({
                        "reference": reference,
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

            # ==================================
            # Paired moving-block bootstrap
            # ==================================

            for block in BLOCK_LENGTHS:

                result = block_bootstrap(
                    base_error,
                    model_error,
                    block,
                    folds,
                    reps=BOOTSTRAP_REPS,
                )

                bootstrap_rows.append({
                    "reference": reference,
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

                if block == 20:

                    summary_rows.append({
                        "reference": reference,
                        "model": name,
                        "rmse_change_pct":
                            rmse_change,
                        "mae_change_pct":
                            mae_change,
                        **result,
                    })

            # ==================================
            # Error-tail analysis
            # ==================================

            for q in [
                0.50, 0.90, 0.95, 0.99, 1.0
            ]:

                baseline_quantile = np.quantile(
                    np.abs(base_error),
                    q,
                )

                model_quantile = np.quantile(
                    np.abs(model_error),
                    q,
                )

                tail_rows.append({
                    "reference": reference,
                    "model": name,
                    "quantile": q,
                    "reference_absolute_error":
                        baseline_quantile,
                    "model_absolute_error":
                        model_quantile,
                    "change_pct": 100 * (
                        model_quantile
                        / baseline_quantile - 1
                    ),
                })


    # ==========================================
    # Export statistical results
    # ==========================================

    dm_df = pd.DataFrame(dm_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    tails_df = pd.DataFrame(tail_rows)
    summary = pd.DataFrame(summary_rows)

    dm_df.to_csv(
        OUT / "diffusion_dm_tests_dev.csv",
        index=False,
    )

    bootstrap_df.to_csv(
        OUT / "diffusion_bootstrap_dev.csv",
        index=False,
    )

    tails_df.to_csv(
        OUT / "diffusion_error_tails_dev.csv",
        index=False,
    )

    summary.to_csv(
        OUT / "diffusion_statistical_summary_dev.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("STATISTICAL SUMMARY: 20-DAY BOOTSTRAP")
    print("=" * 75)

    print(
        summary[
            [
                "reference",
                "model",
                "rmse_change_pct",
                "mae_change_pct",
                "rmse_ci_lower",
                "rmse_ci_upper",
                "mae_ci_lower",
                "mae_ci_upper",
                "bootstrap_fraction_rmse_improved",
            ]
        ].to_string(
            index=False,
            float_format="%.6f",
        )
    )

    print("\nPaired forecast alignment: PASS")
    print("Test-period exclusion: PASS")
    print("Results saved to:", OUT)


if __name__ == "__main__":
    main()

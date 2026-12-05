
"""Generate development-only financial diffusion scaling features."""

from pathlib import Path

import numpy as np
import pandas as pd

from diffusion_scaling import (
    diffusion_exponent,
    rolling_diffusion_exponent,
)


ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    ROOT / "data" / "raw" / "SP500_2011_2026.csv"
)

BASELINE_FILE = (
    ROOT / "data" / "processed" / "ml_dataset_v1.csv"
)

PHYSICS_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_physics_dev.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_diffusion_dev.csv"
)

COMBINED_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_all_physics_dev.csv"
)

TABLE_DIR = ROOT / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

DEV_END = pd.Timestamp("2023-03-21")
TEST_START = pd.Timestamp("2023-03-29")

WINDOWS = (252, 504)
SCALES = (1, 2, 4, 8, 16)
LAG = 1


def main():

    # ==========================================
    # 1. Load and isolate development data
    # ==========================================

    raw = pd.read_csv(
        RAW_FILE, parse_dates=["Date"]
    )

    raw = raw.loc[
        raw["Date"] <= DEV_END
    ].copy()

    baseline = pd.read_csv(
        BASELINE_FILE, parse_dates=["Date"]
    )

    baseline = baseline.loc[
        baseline["Date"] <= DEV_END
    ].copy().reset_index(drop=True)

    assert len(baseline) == 2990

    assert (
        baseline["split"].value_counts().to_dict()
        == {
            "train": 2429,
            "val": 556,
            "purged": 5,
        }
    )

    assert baseline["Date"].max() == DEV_END
    assert baseline["Date"].max() < TEST_START

    assert "test" not in baseline["split"].unique()

    assert baseline["Date"].is_unique
    assert baseline["Date"].is_monotonic_increasing

    print("=" * 75)
    print("DEVELOPMENT DATASET")
    print("=" * 75)

    print("Rows:", len(baseline))
    print("Start:", baseline["Date"].min().date())
    print("End:", baseline["Date"].max().date())

    print(
        baseline["split"]
        .value_counts()
        .to_string()
    )

    print("Test-period exclusion: PASS")


    # ==========================================
    # 2. Reproduce original log returns
    # ==========================================

    close = raw.set_index("Date")["Close"]
    dates = close.index

    assert not dates.hasnans
    assert dates.is_unique
    assert dates.is_monotonic_increasing

    assert np.isfinite(close).all()
    assert (close > 0).all()

    returns = np.log(close).diff()

    assert baseline["Date"].isin(dates).all()

    np.testing.assert_allclose(
        returns.loc[baseline["Date"]].to_numpy(),
        baseline["r"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )

    print("\nOriginal return consistency: PASS")


    # ==========================================
    # 3. Generate rolling diffusion features
    # ==========================================

    features = pd.DataFrame(index=dates)
    diagnostics = pd.DataFrame(index=dates)

    print("\n" + "=" * 75)
    print("ROLLING DIFFUSION FEATURES")
    print("=" * 75)

    for window in WINDOWS:

        for centered in [False, True]:

            variant = (
                "centered" if centered else "raw"
            )

            column = f"diff_{variant}_{window}"

            values = rolling_diffusion_exponent(
                returns,
                window=window,
                scales=SCALES,
                centered=centered,
                lag=LAG,
            )

            warmup = window + LAG

            assert values.iloc[:warmup].isna().all()

            assert np.isfinite(
                values.iloc[warmup:]
            ).all()

            assert (
                values.first_valid_index()
                == dates[warmup]
            )

            features[column] = values

            # Log-log fit diagnostics.
            def get_r_squared(x):

                result = diffusion_exponent(
                    x,
                    scales=SCALES,
                    centered=centered,
                    return_details=True,
                )

                return result["r_squared"]

            diagnostics[f"{column}_r2"] = (
                returns.shift(LAG)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .apply(
                    get_r_squared,
                    raw=True,
                )
            )

            valid = values.dropna()

            print(
                f"{column:22s} | "
                f"first={valid.index[0].date()} | "
                f"valid={len(valid)}"
            )


    # ==========================================
    # 4. Verify causal feature alignment
    # ==========================================

    for window in WINDOWS:

        for centered in [False, True]:

            variant = (
                "centered" if centered else "raw"
            )

            column = f"diff_{variant}_{window}"

            for idx in [
                window + LAG,
                1000,
                len(returns) - 1,
            ]:

                expected = diffusion_exponent(
                    returns.iloc[
                        idx-window:idx
                    ],
                    scales=SCALES,
                    centered=centered,
                )

                observed = (
                    features[column].iloc[idx]
                )

                assert np.isclose(
                    observed,
                    expected,
                )

    print("\nPast-only alignment: PASS")


    # ==========================================
    # 5. Create diffusion-only dataset
    # ==========================================

    augmented = baseline.merge(
        features.reset_index(),
        on="Date",
        how="left",
        validate="one_to_one",
    )

    pd.testing.assert_frame_equal(
        augmented[baseline.columns],
        baseline,
    )

    assert augmented.shape == (2990, 16)

    feature_columns = features.columns.tolist()

    complete = augmented[
        feature_columns
    ].notna().all(axis=1)

    matched = augmented.loc[
        complete
        & augmented["split"].isin(["train", "val"])
    ]

    assert len(matched) == 2502

    assert (
        matched["split"].value_counts().to_dict()
        == {
            "train": 1946,
            "val": 556,
        }
    )

    print("\n" + "=" * 75)
    print("DIFFUSION-ONLY DATASET")
    print("=" * 75)

    print("Shape:", augmented.shape)

    print(
        "First complete date:",
        matched["Date"].min().date(),
    )

    print(
        matched["split"]
        .value_counts()
        .to_string()
    )

    augmented.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )


    # ==========================================
    # 6. Combine all three physics components
    # ==========================================

    physics = pd.read_csv(
        PHYSICS_FILE,
        parse_dates=["Date"],
    )

    assert physics.shape == (2990, 24)

    assert "test" not in physics["split"].unique()

    pd.testing.assert_frame_equal(
        physics[baseline.columns],
        baseline,
    )

    combined = physics.merge(
        features.reset_index(),
        on="Date",
        how="left",
        validate="one_to_one",
    )

    pd.testing.assert_frame_equal(
        combined[physics.columns],
        physics,
    )

    assert combined.shape == (2990, 28)

    all_physics_columns = [
        col
        for col in combined.columns
        if col.startswith(
            ("hurst_", "pe_", "diff_")
        )
    ]

    assert len(all_physics_columns) == 16

    combined_complete = (
        combined[all_physics_columns]
        .notna()
        .all(axis=1)
    )

    combined_matched = combined.loc[
        combined_complete
        & combined["split"].isin(["train", "val"])
    ]

    assert len(combined_matched) == 2502

    assert (
        combined_matched["split"]
        .value_counts()
        .to_dict()
        == {
            "train": 1946,
            "val": 556,
        }
    )

    combined.to_csv(
        COMBINED_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    print("\n" + "=" * 75)
    print("ALL-PHYSICS DATASET")
    print("=" * 75)

    print("Shape:", combined.shape)
    print("Physics features:", len(all_physics_columns))
    print("Matched rows:", len(combined_matched))

    print(
        "First complete date:",
        combined_matched["Date"].min().date(),
    )


    # ==========================================
    # 7. Training-only feature statistics
    # ==========================================

    train = matched.loc[
        matched["split"].eq("train")
    ]

    summary = train[
        feature_columns
    ].describe().T

    summary["missing_train_rows"] = (
        augmented.loc[
            augmented["split"].eq("train"),
            feature_columns,
        ].isna().sum()
    )

    summary.index.name = "feature"

    print("\n" + "=" * 75)
    print("TRAINING-ONLY DIFFUSION STATISTICS")
    print("=" * 75)

    print(
        summary.to_string(
            float_format="%.6f"
        )
    )

    summary.to_csv(
        TABLE_DIR
        / "diffusion_feature_summary_dev.csv"
    )


    # ==========================================
    # 8. Power-law regression diagnostics
    # ==========================================

    train_dates = train["Date"]

    train_diagnostics = diagnostics.loc[
        train_dates
    ]

    diagnostic_summary = (
        train_diagnostics.describe().T
    )

    diagnostic_summary[
        "fraction_r2_below_0.95"
    ] = (
        train_diagnostics < 0.95
    ).mean()

    print("\n" + "=" * 75)
    print("LOG-LOG REGRESSION DIAGNOSTICS")
    print("=" * 75)

    print(
        diagnostic_summary.to_string(
            float_format="%.6f"
        )
    )

    diagnostic_summary.to_csv(
        TABLE_DIR
        / "diffusion_fit_diagnostics_train.csv"
    )

    diagnostics.reset_index().to_csv(
        TABLE_DIR
        / "diffusion_rolling_diagnostics_dev.csv",
        index=False,
        date_format="%Y-%m-%d",
    )


    # ==========================================
    # 9. Final checks
    # ==========================================

    for dataset in [augmented, combined]:

        assert "test" not in dataset["split"].unique()

        assert dataset["Date"].max() == DEV_END

        assert (
            dataset["split"].value_counts().to_dict()
            == {
                "train": 2429,
                "val": 556,
                "purged": 5,
            }
        )

    print("\n" + "=" * 75)
    print("EXPORT COMPLETED")
    print("=" * 75)

    print("Saved:", OUTPUT_FILE.relative_to(ROOT))
    print("Saved:", COMBINED_FILE.relative_to(ROOT))

    print("Original baseline preservation: PASS")
    print("Combined physics alignment: PASS")
    print("Original purge preservation: PASS")
    print("Test-period exclusion: PASS")

    print("\nAll feature-generation checks: PASS")


if __name__ == "__main__":
    main()

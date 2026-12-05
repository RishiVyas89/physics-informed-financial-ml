
"""Build development-only rolling permutation entropy features."""

from pathlib import Path

import numpy as np
import pandas as pd

from permutation_entropy import rolling_permutation_entropy


ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "SP500_2011_2026.csv"

BASELINE_FILE = (
    ROOT / "data" / "processed" / "ml_dataset_v1.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "ml_dataset_v1_pe_dev.csv"
)

SUMMARY_FILE = (
    ROOT / "results" / "tables" / "pe_feature_summary_dev.csv"
)

DEV_END = pd.Timestamp("2023-03-21")
TEST_START = pd.Timestamp("2023-03-29")

WINDOWS = (252, 504)
ORDERS = (3, 4)
DELAY = 1
LAG = 1


def main():

    # ==============================================
    # 1. Load and isolate development observations
    # ==============================================

    raw = pd.read_csv(RAW_FILE, parse_dates=["Date"])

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

    expected_counts = {
        "train": 2429,
        "val": 556,
        "purged": 5,
    }

    assert (
        baseline["split"].value_counts().to_dict()
        == expected_counts
    )

    assert baseline["Date"].max() == DEV_END
    assert baseline["Date"].max() < TEST_START
    assert "test" not in baseline["split"].unique()

    assert baseline["Date"].is_unique
    assert baseline["Date"].is_monotonic_increasing

    print("=" * 70)
    print("DEVELOPMENT DATASET")
    print("=" * 70)

    print("Rows:", len(baseline))
    print("First date:", baseline["Date"].min().date())
    print("Last date:", baseline["Date"].max().date())

    print(baseline["split"].value_counts().to_string())

    print("Test-period exclusion: PASS")


    # ==============================================
    # 2. Reproduce original financial returns
    # ==============================================

    close = raw.set_index("Date")["Close"]

    dates = close.index

    if (
        dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            "Raw prices must have unique chronological dates."
        )

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Invalid closing prices.")

    returns = np.log(close).diff()

    assert baseline["Date"].isin(dates).all()

    np.testing.assert_allclose(
        returns.loc[baseline["Date"]].to_numpy(),
        baseline["r"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        returns.abs().loc[baseline["Date"]].to_numpy(),
        baseline["abs_r"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )

    print("\nOriginal return consistency: PASS")


    # ==============================================
    # 3. Generate eight rolling entropy features
    # ==============================================

    features = pd.DataFrame(index=dates)

    print("\n" + "=" * 70)
    print("ROLLING PERMUTATION ENTROPY FEATURES")
    print("=" * 70)

    series_map = {
        "r": returns,
        "abs_r": returns.abs(),
    }

    for name, series in series_map.items():

        for window in WINDOWS:

            for order in ORDERS:

                column = f"pe_{name}_{window}_m{order}"

                values = rolling_permutation_entropy(
                    series,
                    window=window,
                    order=order,
                    delay=DELAY,
                    lag=LAG,
                )

                # First raw return is NaN.
                # lag=1 adds another observation
                # to the warm-up requirement.
                warmup = window + LAG

                assert values.iloc[:warmup].isna().all()

                assert np.isfinite(
                    values.iloc[warmup:]
                ).all()

                valid = values.dropna()

                assert valid.between(0, 1).all()

                assert (
                    values.first_valid_index()
                    == dates[warmup]
                )

                features[column] = values

                print(
                    f"{column:22s} | "
                    f"first={valid.index[0].date()} | "
                    f"valid={len(valid)}"
                )


    # ==============================================
    # 4. Merge without changing original data
    # ==============================================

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

    feature_columns = features.columns.tolist()

    assert len(feature_columns) == 8
    assert len(augmented) == len(baseline)
    assert augmented.shape[1] == 20

    assert augmented["Date"].max() == DEV_END
    assert "test" not in augmented["split"].unique()

    print("\nOriginal baseline preservation: PASS")


    # ==============================================
    # 5. Summarize complete observations
    # ==============================================

    complete = augmented[
        feature_columns
    ].notna().all(axis=1)

    print("\n" + "=" * 70)
    print("COMPLETE FEATURE AVAILABILITY")
    print("=" * 70)

    print("Dataset shape:", augmented.shape)

    print(
        "First complete date:",
        augmented.loc[complete, "Date"].min().date()
    )

    print(
        "Rows with all eight features:",
        complete.sum()
    )

    print(
        augmented.loc[complete, "split"]
        .value_counts()
        .to_string()
    )


    # ==============================================
    # 6. Training-only descriptive statistics
    # ==============================================

    train = augmented.loc[
        complete & augmented["split"].eq("train"),
        feature_columns,
    ]

    summary = train.describe().T

    summary["missing_train_rows"] = (
        augmented.loc[
            augmented["split"].eq("train"),
            feature_columns,
        ].isna().sum()
    )

    summary.index.name = "feature"

    print("\n" + "=" * 70)
    print("TRAINING-ONLY FEATURE STATISTICS")
    print("=" * 70)

    print(
        summary.to_string(float_format="%.6f")
    )


    # ==============================================
    # 7. Save separate development files
    # ==============================================

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    SUMMARY_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    augmented.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    summary.to_csv(SUMMARY_FILE)

    print("\n" + "=" * 70)
    print("EXPORT COMPLETED")
    print("=" * 70)

    print("Saved:", OUTPUT_FILE.relative_to(ROOT))
    print("Saved:", SUMMARY_FILE.relative_to(ROOT))

    print("\nAll feature-generation checks: PASS")


if __name__ == "__main__":
    main()

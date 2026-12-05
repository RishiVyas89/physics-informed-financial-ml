
"""Combined Hurst and permutation entropy evaluation."""

from pathlib import Path

import pandas as pd
import numpy as np

import walk_forward_pe as wf


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

PE_FILE = DATA_DIR / "ml_dataset_v1_pe_dev.csv"
HURST_FILE = DATA_DIR / "ml_dataset_v1_hurst.csv"

OUTPUT_FILE = (
    DATA_DIR / "ml_dataset_v1_physics_dev.csv"
)

DEV_END = pd.Timestamp("2023-03-21")

SIGNED_HURST = [
    "hurst_r_252",
    "hurst_r_504",
]

ABSOLUTE_HURST = [
    "hurst_abs_r_252",
    "hurst_abs_r_504",
]

ALL_HURST = SIGNED_HURST + ABSOLUTE_HURST

ALL_PE = wf.SIGNED_PE + wf.ABSOLUTE_PE


def main():

    # ==========================================
    # 1. Load development-only observations
    # ==========================================

    pe = pd.read_csv(
        PE_FILE, parse_dates=["Date"]
    )

    hurst = pd.read_csv(
        HURST_FILE, parse_dates=["Date"]
    )

    hurst = hurst.loc[
        hurst["Date"] <= DEV_END
    ].copy().reset_index(drop=True)

    assert len(pe) == 2990
    assert len(hurst) == 2990

    assert "test" not in pe["split"].unique()
    assert "test" not in hurst["split"].unique()

    assert pe["Date"].is_unique
    assert hurst["Date"].is_unique

    assert pe["Date"].is_monotonic_increasing
    assert hurst["Date"].is_monotonic_increasing

    pd.testing.assert_frame_equal(
        pe[["Date", "split"]],
        hurst[["Date", "split"]],
    )


    # ==========================================
    # 2. Align Hurst to the past-only convention
    # ==========================================

    # Shift before removing purged observations.
    # Purged dates remain valid historical inputs.

    lagged_hurst = hurst[ALL_HURST].shift(1)

    for col in ALL_HURST:

        np.testing.assert_allclose(
            lagged_hurst[col].iloc[1:].to_numpy(),
            hurst[col].iloc[:-1].to_numpy(),
            equal_nan=True,
        )

    lagged_hurst.insert(
        0, "Date", hurst["Date"]
    )

    print("Past-only Hurst alignment: PASS")


    # ==========================================
    # 3. Merge physics features
    # ==========================================

    combined = pe.merge(
        lagged_hurst,
        on="Date",
        how="left",
        validate="one_to_one",
    )

    pd.testing.assert_frame_equal(
        combined[pe.columns],
        pe,
    )

    assert len(combined) == 2990
    assert combined.shape[1] == 24

    complete = combined[
        ALL_PE + ALL_HURST
    ].notna().all(axis=1)

    matched = combined.loc[
        complete
        & combined["split"].isin(["train", "val"])
    ]

    print("\nCOMBINED PHYSICS DATASET")
    print("=" * 65)

    print("Shape:", combined.shape)
    print("Matched rows:", len(matched))

    print(
        "First complete date:",
        matched["Date"].min().date()
    )

    print(
        matched["split"]
        .value_counts()
        .to_string()
    )

    assert len(matched) == 2502

    assert (
        matched["split"].value_counts().to_dict()
        == {"train": 1946, "val": 556}
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    print("\nSaved:", OUTPUT_FILE.relative_to(ROOT))

    print("Original dataset preservation: PASS")
    print("Test-period exclusion: PASS")
    print("Combined feature alignment: PASS")


if __name__ == "__main__":
    main()

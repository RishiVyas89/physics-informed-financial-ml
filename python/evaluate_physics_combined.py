
"""Evaluate combined Hurst and permutation entropy features."""

from pathlib import Path

import numpy as np
import pandas as pd

import walk_forward_pe as wf


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_physics_dev.csv"
)

# Separate output directory prevents overwriting
# the previous permutation entropy results.
OUT = ROOT / "results" / "tables" / "physics_combined"
OUT.mkdir(parents=True, exist_ok=True)


BASE = wf.BASE_FEATURES

SIGNED_HURST = [
    "hurst_r_252",
    "hurst_r_504",
]

ABSOLUTE_HURST = [
    "hurst_abs_r_252",
    "hurst_abs_r_504",
]

ALL_HURST = SIGNED_HURST + ABSOLUTE_HURST

SIGNED_PE = wf.SIGNED_PE
ABSOLUTE_PE = wf.ABSOLUTE_PE

ALL_PE = SIGNED_PE + ABSOLUTE_PE


FEATURE_SETS = {

    "E0 Conventional":
        BASE,

    "E1 All Hurst":
        BASE + ALL_HURST,

    "E1 Signed Hurst":
        BASE + SIGNED_HURST,

    "E1 Absolute Hurst":
        BASE + ABSOLUTE_HURST,

    "E2 All PE":
        BASE + ALL_PE,

    "E2 Signed PE":
        BASE + SIGNED_PE,

    "E2 Absolute PE":
        BASE + ABSOLUTE_PE,

    "E3 All Physics":
        BASE + ALL_HURST + ALL_PE,

    "E3 Absolute Physics":
        BASE + ABSOLUTE_HURST + ABSOLUTE_PE,
}


def main():

    # ==========================================
    # 1. Validate combined dataset
    # ==========================================

    df = pd.read_csv(
        DATA_FILE, parse_dates=["Date"]
    )

    assert df.shape == (2990, 24)
    assert "test" not in df["split"].unique()

    assert df["Date"].max() == pd.Timestamp(
        "2023-03-21"
    )

    all_columns = list(dict.fromkeys(
        col
        for columns in FEATURE_SETS.values()
        for col in columns
    ))

    matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(subset=all_columns + [wf.TARGET])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(matched) == 2502

    assert (
        matched["split"].value_counts().to_dict()
        == {"train": 1946, "val": 556}
    )

    assert np.isfinite(
        matched[all_columns + [wf.TARGET]]
        .to_numpy()
    ).all()

    print("=" * 75)
    print("COMBINED PHYSICS FEATURE EVALUATION")
    print("=" * 75)

    print("Matched rows:", len(matched))
    print("Feature configurations:", len(FEATURE_SETS))
    print("Test rows: 0")

    for name, columns in FEATURE_SETS.items():
        print(f"{name:<25} {len(columns):>3} features")


    # ==========================================
    # 2. Reuse existing walk-forward engine
    # ==========================================

    wf.DATA_FILE = DATA_FILE
    wf.OUT = OUT
    wf.FEATURE_SETS = FEATURE_SETS
    wf.BASELINE = "E0 Conventional"

    # The original evaluation engine uses
    # E2 All PE to establish matched dates.
    # Our combined dataset has already been
    # checked for complete Hurst + PE features.

    pe_matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(
            subset=FEATURE_SETS["E2 All PE"]
            + [wf.TARGET]
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    pd.testing.assert_series_equal(
        matched["Date"],
        pe_matched["Date"],
    )

    wf.main()


    # ==========================================
    # 3. Rename combined experiment exports
    # ==========================================

    exports = {
        "pe_walk_forward_folds.csv":
            "physics_walk_forward_folds.csv",

        "pe_walk_forward_pooled.csv":
            "physics_walk_forward_pooled.csv",

        "pe_walk_forward_predictions.csv":
            "physics_walk_forward_predictions.csv",
    }

    for old, new in exports.items():
        (OUT / old).replace(OUT / new)


    # ==========================================
    # 4. Reproduce previous PE-only results
    # ==========================================

    previous = pd.read_csv(
        ROOT / "results" / "tables"
        / "pe_walk_forward_predictions.csv",
        parse_dates=["Date"],
    )

    current = pd.read_csv(
        OUT / "physics_walk_forward_predictions.csv",
        parse_dates=["Date"],
    )

    for name in [
        "E0 Conventional",
        "E2 All PE",
        "E2 Signed PE",
        "E2 Absolute PE",
    ]:

        old = (
            previous.loc[previous["model"].eq(name)]
            .sort_values("Date")
            .reset_index(drop=True)
        )

        new = (
            current.loc[current["model"].eq(name)]
            .sort_values("Date")
            .reset_index(drop=True)
        )

        assert len(old) == len(new) == 1008

        pd.testing.assert_series_equal(
            old["Date"], new["Date"]
        )

        np.testing.assert_allclose(
            old["actual"],
            new["actual"],
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            old["prediction"],
            new["prediction"],
            rtol=1e-8,
            atol=1e-10,
        )

        print(f"{name}: reproduction PASS")


    # ==========================================
    # 5. Ranked final results
    # ==========================================

    pooled = pd.read_csv(
        OUT / "physics_walk_forward_pooled.csv"
    )

    ranked = pooled.sort_values("rmse")

    print("\n" + "=" * 75)
    print("FINAL COMBINED PHYSICS RANKING")
    print("=" * 75)

    print(
        ranked.to_string(
            index=False,
            float_format="%.6f"
        )
    )

    print("\nPrevious PE results reproduced: PASS")
    print("Matched Hurst and PE dates: PASS")
    print("Original test period reserved: PASS")

    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()


"""Evaluate diffusion scaling and combined physics features."""

from pathlib import Path

import numpy as np
import pandas as pd

import walk_forward_pe as wf


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_all_physics_dev.csv"
)

OUT = (
    ROOT / "results" / "tables"
    / "diffusion_combined"
)

OUT.mkdir(parents=True, exist_ok=True)

PREVIOUS_FILE = (
    ROOT / "results" / "tables"
    / "physics_combined"
    / "physics_walk_forward_predictions.csv"
)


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

RAW_DIFFUSION = [
    "diff_raw_252",
    "diff_raw_504",
]

CENTERED_DIFFUSION = [
    "diff_centered_252",
    "diff_centered_504",
]

ALL_DIFFUSION = (
    RAW_DIFFUSION + CENTERED_DIFFUSION
)

ABSOLUTE_PHYSICS = (
    BASE + ABSOLUTE_HURST + ABSOLUTE_PE
)


FEATURE_SETS = {

    "E0 Conventional":
        BASE,

    "E2 All PE":
        BASE + ALL_PE,

    "E3 Absolute Physics":
        ABSOLUTE_PHYSICS,

    "E4 All Diffusion":
        BASE + ALL_DIFFUSION,

    "E4 Raw Diffusion":
        BASE + RAW_DIFFUSION,

    "E4 Centered Diffusion":
        BASE + CENTERED_DIFFUSION,

    "E5 All Physics":
        BASE + ALL_HURST + ALL_PE
        + ALL_DIFFUSION,

    "E5 Absolute + Diffusion":
        ABSOLUTE_PHYSICS + ALL_DIFFUSION,

    "E5 Absolute + Raw":
        ABSOLUTE_PHYSICS + RAW_DIFFUSION,

    "E5 Absolute + Centered":
        ABSOLUTE_PHYSICS + CENTERED_DIFFUSION,
}


def main():

    # ==========================================
    # 1. Validate the complete physics dataset
    # ==========================================

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
    )

    assert df.shape == (2990, 28)

    assert "test" not in df["split"].unique()

    assert df["Date"].max() == pd.Timestamp(
        "2023-03-21"
    )

    assert df["Date"].is_unique
    assert df["Date"].is_monotonic_increasing

    assert (
        df["split"].value_counts().to_dict()
        == {
            "train": 2429,
            "val": 556,
            "purged": 5,
        }
    )

    all_columns = list(dict.fromkeys(
        col
        for columns in FEATURE_SETS.values()
        for col in columns
    ))

    assert len(all_columns) == 24

    matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(subset=all_columns + [wf.TARGET])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(matched) == 2502

    assert (
        matched["split"].value_counts().to_dict()
        == {
            "train": 1946,
            "val": 556,
        }
    )

    assert np.isfinite(
        matched[all_columns + [wf.TARGET]]
        .to_numpy()
    ).all()

    print("=" * 75)
    print("DIFFUSION AND COMBINED PHYSICS EVALUATION")
    print("=" * 75)

    print("Matched rows:", len(matched))
    print("Candidate predictors:", len(all_columns))
    print("Configurations:", len(FEATURE_SETS))
    print("Test rows: 0")

    for name, columns in FEATURE_SETS.items():

        print(
            f"{name:<28} "
            f"{len(columns):>3} features"
        )


    # ==========================================
    # 2. Confirm matching with previous engine
    # ==========================================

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

    print("\nMatched feature availability: PASS")


    # ==========================================
    # 3. Reuse walk-forward Ridge engine
    # ==========================================

    wf.DATA_FILE = DATA_FILE
    wf.OUT = OUT
    wf.FEATURE_SETS = FEATURE_SETS
    wf.BASELINE = "E0 Conventional"

    wf.main()


    # ==========================================
    # 4. Rename exported results
    # ==========================================

    exports = {
        "pe_walk_forward_folds.csv":
            "diffusion_walk_forward_folds.csv",

        "pe_walk_forward_pooled.csv":
            "diffusion_walk_forward_pooled.csv",

        "pe_walk_forward_predictions.csv":
            "diffusion_walk_forward_predictions.csv",
    }

    for old, new in exports.items():

        (OUT / old).replace(OUT / new)


    # ==========================================
    # 5. Reproduce earlier model predictions
    # ==========================================

    previous = pd.read_csv(
        PREVIOUS_FILE,
        parse_dates=["Date"],
    )

    current = pd.read_csv(
        OUT / "diffusion_walk_forward_predictions.csv",
        parse_dates=["Date"],
    )

    for name in [
        "E0 Conventional",
        "E2 All PE",
        "E3 Absolute Physics",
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
            old["Date"],
            new["Date"],
        )

        pd.testing.assert_series_equal(
            old["fold"],
            new["fold"],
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
    # 6. Compare against both reference models
    # ==========================================

    pooled = pd.read_csv(
        OUT / "diffusion_walk_forward_pooled.csv"
    )

    reference = pooled.loc[
        pooled["model"].eq("E3 Absolute Physics")
    ].iloc[0]

    pooled["rmse_vs_E3_pct"] = 100 * (
        pooled["rmse"] / reference["rmse"] - 1
    )

    pooled["mae_vs_E3_pct"] = 100 * (
        pooled["mae"] / reference["mae"] - 1
    )

    ranked = (
        pooled.sort_values("rmse")
        .reset_index(drop=True)
    )

    ranked.to_csv(
        OUT / "diffusion_model_ranking.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL DIFFUSION AND PHYSICS RANKING")
    print("=" * 75)

    print(
        ranked[
            [
                "model",
                "rmse",
                "mae",
                "rmse_change_pct",
                "mae_change_pct",
                "rmse_vs_E3_pct",
            ]
        ].to_string(
            index=False,
            float_format="%.6f",
        )
    )

    print("\nPrevious model reproduction: PASS")
    print("Matched forecasting observations: PASS")
    print("Original test-period exclusion: PASS")

    print("Results saved to:", OUT)


if __name__ == "__main__":
    main()

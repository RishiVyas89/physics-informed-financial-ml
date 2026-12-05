
"""Walk-forward evaluation of permutation entropy features."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import rmse


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_pe_dev.csv"
)

OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


BASE_FEATURES = [
    "r",
    "r_lag1",
    "r_lag2",
    "abs_r",
    "RV5_past",
    "RV22_past",
    "sigma20",
    "M10",
]

SIGNED_PE = [
    "pe_r_252_m3",
    "pe_r_252_m4",
    "pe_r_504_m3",
    "pe_r_504_m4",
]

ABSOLUTE_PE = [
    "pe_abs_r_252_m3",
    "pe_abs_r_252_m4",
    "pe_abs_r_504_m3",
    "pe_abs_r_504_m4",
]

TARGET = "RV5_target"

FEATURE_SETS = {
    "E0 Conventional": BASE_FEATURES,

    "E2 All PE":
        BASE_FEATURES + SIGNED_PE + ABSOLUTE_PE,

    "E2 Signed PE":
        BASE_FEATURES + SIGNED_PE,

    "E2 Absolute PE":
        BASE_FEATURES + ABSOLUTE_PE,
}

BASELINE = "E0 Conventional"

ALPHAS = [
    1e-3, 1e-2, 0.1, 1,
    10, 100, 1e3, 1e4,
]

GAP = 5
BLOCK_SIZE = 252
N_SPLITS = 4

DEV_END = pd.Timestamp("2023-03-21")


def mae(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.mean(np.abs(actual - predicted))
    )


def fit_ridge(rows, columns, alpha):

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha),
    )

    return model.fit(
        rows[columns],
        rows[TARGET],
    )


def main():

    # ==========================================
    # 1. Matched development observations
    # ==========================================

    df = pd.read_csv(
        DATA_FILE, parse_dates=["Date"]
    )

    assert "test" not in df["split"].unique()
    assert df["Date"].max() <= DEV_END
    assert df["Date"].is_unique
    assert df["Date"].is_monotonic_increasing

    matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(
            subset=FEATURE_SETS["E2 All PE"]
            + [TARGET]
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(matched) == 2502

    assert (
        matched["split"].value_counts().to_dict()
        == {"train": 1946, "val": 556}
    )

    assert np.isfinite(
        matched[
            FEATURE_SETS["E2 All PE"] + [TARGET]
        ].to_numpy()
    ).all()

    print("=" * 75)
    print("PERMUTATION ENTROPY WALK-FORWARD EVALUATION")
    print("=" * 75)

    print("Matched development rows:", len(matched))
    print("Start:", matched["Date"].min().date())
    print("End:", matched["Date"].max().date())

    print(
        matched["split"].value_counts().to_string()
    )

    print("Test rows: 0")
    print("Purged rows used for fitting: 0")


    # ==========================================
    # 2. Outer chronological folds
    # ==========================================

    folds = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=BLOCK_SIZE,
        gap=GAP,
    )

    fold_results = []
    prediction_rows = []

    for fold, (train_idx, score_idx) in enumerate(
        folds.split(matched), start=1
    ):

        train = matched.iloc[train_idx]
        score = matched.iloc[score_idx]

        assert train["Date"].max() < score["Date"].min()

        assert (
            score_idx[0] - train_idx[-1] - 1
            == GAP
        )


        # ======================================
        # 3. Inner regularization tuning
        # ======================================

        inner_train = train.iloc[
            :-(BLOCK_SIZE + GAP)
        ]

        inner_val = train.iloc[-BLOCK_SIZE:]

        assert len(inner_train) > 0

        assert (
            inner_train["Date"].max()
            < inner_val["Date"].min()
        )

        assert (
            inner_val.index[0]
            - inner_train.index[-1] - 1
            == GAP
        )

        print("\n" + "-" * 75)

        print(
            f"Fold {fold} | "
            f"{score['Date'].iloc[0].date()} "
            f"to {score['Date'].iloc[-1].date()}"
        )

        print(
            f"Outer train={len(train)} | "
            f"Inner train={len(inner_train)} | "
            f"Inner val={len(inner_val)} | "
            f"Score={len(score)}"
        )

        for name, columns in FEATURE_SETS.items():

            tuning_errors = {}

            for alpha in ALPHAS:

                model = fit_ridge(
                    inner_train, columns, alpha
                )

                prediction = model.predict(
                    inner_val[columns]
                )

                tuning_errors[alpha] = rmse(
                    inner_val[TARGET],
                    prediction,
                )

            best_alpha = min(
                tuning_errors,
                key=tuning_errors.get,
            )


            # ==================================
            # 4. Refit on outer training data
            # ==================================

            model = fit_ridge(
                train, columns, best_alpha
            )

            prediction = model.predict(
                score[columns]
            )

            actual = score[TARGET].to_numpy()

            fold_rmse = rmse(actual, prediction)
            fold_mae = mae(actual, prediction)

            fold_results.append({
                "fold": fold,
                "model": name,
                "alpha": best_alpha,
                "train_rows": len(train),
                "score_rows": len(score),
                "score_start": score["Date"].iloc[0],
                "score_end": score["Date"].iloc[-1],
                "rmse": fold_rmse,
                "mae": fold_mae,
            })

            for date, y, pred in zip(
                score["Date"], actual, prediction
            ):

                prediction_rows.append({
                    "Date": date,
                    "fold": fold,
                    "model": name,
                    "actual": y,
                    "prediction": pred,
                })

            print(
                f"  {name:<20} "
                f"alpha={best_alpha:>7g} "
                f"RMSE={fold_rmse:.6f} "
                f"MAE={fold_mae:.6f}"
            )


    # ==========================================
    # 5. Pooled performance
    # ==========================================

    predictions = pd.DataFrame(prediction_rows)
    fold_df = pd.DataFrame(fold_results)

    pooled_rows = []

    baseline_predictions = predictions.loc[
        predictions["model"].eq(BASELINE)
    ]

    baseline_rmse = rmse(
        baseline_predictions["actual"],
        baseline_predictions["prediction"],
    )

    baseline_mae = mae(
        baseline_predictions["actual"],
        baseline_predictions["prediction"],
    )

    for name in FEATURE_SETS:

        subset = predictions.loc[
            predictions["model"].eq(name)
        ]

        assert len(subset) == 1008

        assert subset["Date"].is_unique

        assert np.array_equal(
            subset["Date"].to_numpy(),
            baseline_predictions["Date"].to_numpy(),
        )

        assert np.array_equal(
            subset["actual"].to_numpy(),
            baseline_predictions["actual"].to_numpy(),
        )

        pooled_rmse = rmse(
            subset["actual"],
            subset["prediction"],
        )

        pooled_mae = mae(
            subset["actual"],
            subset["prediction"],
        )

        pooled_rows.append({
            "model": name,
            "forecast_rows": len(subset),
            "rmse": pooled_rmse,
            "mae": pooled_mae,
            "rmse_change_pct": (
                100 * (pooled_rmse / baseline_rmse - 1)
            ),
            "mae_change_pct": (
                100 * (pooled_mae / baseline_mae - 1)
            ),
        })

    pooled = pd.DataFrame(pooled_rows)

    print("\n" + "=" * 75)
    print("POOLED WALK-FORWARD RESULTS")
    print("=" * 75)

    print(
        pooled.to_string(
            index=False,
            float_format="%.6f",
        )
    )


    # ==========================================
    # 6. Export reproducible results
    # ==========================================

    fold_df.to_csv(
        OUT / "pe_walk_forward_folds.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    pooled.to_csv(
        OUT / "pe_walk_forward_pooled.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "pe_walk_forward_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    print("\nMatched forecast dates: PASS")
    print("Chronological fold checks: PASS")
    print("Five-day purge checks: PASS")
    print("Test-period exclusion: PASS")
    print("Results saved to:", OUT)


if __name__ == "__main__":
    main()

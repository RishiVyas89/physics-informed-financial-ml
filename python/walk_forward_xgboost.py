
"""Development-only conventional XGBoost baseline."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from metrics import rmse, mae, qlike

from walk_forward_pe import (
    BASE_FEATURES,
    SIGNED_PE,
    ABSOLUTE_PE,
    TARGET,
    GAP,
    BLOCK_SIZE,
    N_SPLITS,
    DEV_END,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_all_physics_dev.csv"
)

RIDGE_FILE = (
    ROOT / "results" / "tables"
    / "diffusion_combined"
    / "diffusion_walk_forward_predictions.csv"
)

OUT = ROOT / "results" / "tables" / "xgboost"

HURST = [
    "hurst_r_252",
    "hurst_r_504",
    "hurst_abs_r_252",
    "hurst_abs_r_504",
]

DIFFUSION = [
    "diff_raw_252",
    "diff_raw_504",
    "diff_centered_252",
    "diff_centered_504",
]

ALL_FEATURES = (
    BASE_FEATURES
    + SIGNED_PE
    + ABSOLUTE_PE
    + HURST
    + DIFFUSION
)

MODEL_NAME = "X0 Conventional Fixed"

SEED = 42
POSITIVE_FLOOR = 1e-6

PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.03,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "device": "cpu",
    "random_state": SEED,
    "n_jobs": 2,
    "verbosity": 0,
}


def load_matched_data():

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
    )

    assert df.shape == (2990, 28)
    assert df["Date"].is_unique
    assert df["Date"].is_monotonic_increasing
    assert df["Date"].max() == DEV_END

    assert set(df["split"].unique()) == {
        "train", "val", "purged"
    }

    assert len(ALL_FEATURES) == 24
    assert len(set(ALL_FEATURES)) == 24

    matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(subset=ALL_FEATURES + [TARGET])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(matched) == 2502

    assert matched["split"].value_counts().to_dict() == {
        "train": 1946,
        "val": 556,
    }

    assert np.isfinite(
        matched[ALL_FEATURES + [TARGET]].to_numpy()
    ).all()

    assert (matched[TARGET] > 0).all()
    matched["session_position"] = df["Date"].searchsorted(matched["Date"])

    return matched


def forecast_scores(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()

    # Preserve raw predictions for RMSE and MAE.
    # Apply a common positive floor only for QLIKE.
    positive_pred = np.maximum(
        predicted, POSITIVE_FLOOR
    )

    return {
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "qlike": qlike(actual, positive_pred),
        "qlike_floor_count": int(
            np.sum(predicted < POSITIVE_FLOOR)
        ),
    }


def load_ridge_reference():

    df = pd.read_csv(
        RIDGE_FILE,
        parse_dates=["Date"],
    )

    ridge = (
        df.loc[df["model"].eq("E0 Conventional")]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(ridge) == 1008
    assert ridge["Date"].is_unique
    assert ridge["Date"].max() <= DEV_END

    assert np.isfinite(
        ridge[["actual", "prediction"]].to_numpy()
    ).all()

    return ridge


def verify_alignment(xgb, ridge):
    for frame in (xgb, ridge):
        dates = pd.to_datetime(frame["Date"])
        if not dates.is_unique or not dates.is_monotonic_increasing or not dates.le(DEV_END).all():
            raise ValueError("Invalid development forecast chronology")

    pd.testing.assert_series_equal(
        xgb["Date"],
        ridge["Date"],
    )

    pd.testing.assert_series_equal(
        xgb["fold"],
        ridge["fold"],
        check_dtype=False,
    )

    np.testing.assert_allclose(
        xgb["actual"].to_numpy(),
        ridge["actual"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )


def main():

    matched = load_matched_data()
    ridge = load_ridge_reference()

    print("=" * 75)
    print("CONVENTIONAL XGBOOST BASELINE")
    print("=" * 75)

    print("Matched observations:", len(matched))
    print("Conventional predictors:", len(BASE_FEATURES))
    print("Candidate predictors:", len(ALL_FEATURES))
    print("Original test observations: 0")
    print("Hyperparameter tuning: None")

    print("\nFIXED HYPERPARAMETERS")

    for key, value in PARAMS.items():
        print(f"  {key:<22} {value}")

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=BLOCK_SIZE,
        gap=GAP,
    )

    fold_results = []
    prediction_rows = []

    for fold, (train_idx, score_idx) in enumerate(
        splitter.split(matched), start=1
    ):

        train = matched.iloc[train_idx]
        score = matched.iloc[score_idx]

        assert len(score) == BLOCK_SIZE
        assert train["Date"].max() < score["Date"].min()

        assert (
            score_idx[0] - train_idx[-1] - 1
            == GAP
        )

        model = XGBRegressor(**PARAMS)

        model.fit(
            train[BASE_FEATURES],
            train[TARGET],
        )

        predicted = model.predict(
            score[BASE_FEATURES]
        ).astype(float)

        actual = score[TARGET].to_numpy()

        scores = forecast_scores(
            actual, predicted
        )

        fold_results.append({
            "fold": fold,
            "model": MODEL_NAME,
            "train_rows": len(train),
            "score_rows": len(score),
            "score_start": score["Date"].iloc[0],
            "score_end": score["Date"].iloc[-1],
            **scores,
        })

        for date, y, pred in zip(
            score["Date"],
            actual,
            predicted,
        ):

            prediction_rows.append({
                "Date": date,
                "fold": fold,
                "model": MODEL_NAME,
                "actual": y,
                "prediction": pred,
            })

        print("\n" + "-" * 75)

        print(
            f"Fold {fold} | "
            f"{score['Date'].iloc[0].date()} to "
            f"{score['Date'].iloc[-1].date()}"
        )

        print(
            f"Train={len(train)} | "
            f"Score={len(score)}"
        )

        print(
            f"RMSE={scores['rmse']:.6f} | "
            f"MAE={scores['mae']:.6f} | "
            f"QLIKE={scores['qlike']:.6f}"
        )

        print(
            "QLIKE floor count:",
            scores["qlike_floor_count"],
        )

    predictions = (
        pd.DataFrame(prediction_rows)
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert len(predictions) == 1008
    assert predictions["Date"].is_unique

    verify_alignment(predictions, ridge)

    print("\nMatched Ridge forecast alignment: PASS")

    ridge_scores = forecast_scores(
        ridge["actual"],
        ridge["prediction"],
    )

    xgb_scores = forecast_scores(
        predictions["actual"],
        predictions["prediction"],
    )

    assert np.isclose(
        ridge_scores["rmse"],
        0.014593,
        rtol=0,
        atol=1e-6,
    )

    pooled = pd.DataFrame([
        {
            "model": "Ridge Conventional",
            "forecast_rows": len(ridge),
            **ridge_scores,
        },
        {
            "model": MODEL_NAME,
            "forecast_rows": len(predictions),
            **xgb_scores,
        },
    ])

    for metric in ["rmse", "mae", "qlike"]:

        pooled[f"{metric}_change_pct"] = (
            100 * (
                pooled[metric]
                / ridge_scores[metric] - 1
            )
        )

    print("\n" + "=" * 75)
    print("POOLED WALK-FORWARD COMPARISON")
    print("=" * 75)

    print(
        pooled.to_string(
            index=False,
            float_format="%.6f",
        )
    )

    OUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(fold_results).to_csv(
        OUT / "xgb_fixed_folds.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    predictions.to_csv(
        OUT / "xgb_fixed_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    pooled.to_csv(
        OUT / "xgb_fixed_pooled.csv",
        index=False,
    )

    import json

    with open(
        OUT / "xgb_fixed_parameters.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "model": MODEL_NAME,
                "parameters": PARAMS,
                "features": BASE_FEATURES,
                "positive_floor": POSITIVE_FLOOR,
                "floor_applied_to": "QLIKE only",
                "outer_splits": N_SPLITS,
                "block_size": BLOCK_SIZE,
                "gap": GAP,
            },
            f,
            indent=4,
        )

    print("\nMatched observation checks: PASS")
    print("Chronological fold checks: PASS")
    print("Five-day purge checks: PASS")
    print("Ridge reference reproduction: PASS")
    print("Original test-period exclusion: PASS")

    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()

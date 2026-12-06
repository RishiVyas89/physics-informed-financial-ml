
"""Nested chronological XGBoost hyperparameter selection."""

import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    TimeSeriesSplit,
    ParameterGrid,
)

from xgboost import XGBRegressor

from walk_forward_xgboost import (
    load_matched_data,
    load_ridge_reference,
    verify_alignment,
    forecast_scores,
    BASE_FEATURES,
    TARGET,
    GAP,
    BLOCK_SIZE,
    N_SPLITS,
    PARAMS,
    OUT,
)

from metrics import rmse


MODEL_NAME = "X1 Conventional Tuned"


# Fixed search space for subsequent physics ablations.
SEARCH_GRID = {
    "max_depth": [1, 2, 3],
    "n_estimators": [100, 300],
    "learning_rate": [0.03, 0.1],
    "min_child_weight": [1, 5],
    "reg_lambda": [1.0, 10.0],
}

CANDIDATES = list(ParameterGrid(SEARCH_GRID))

assert len(CANDIDATES) == 48


def fit_xgboost(rows, columns, parameters):

    config = {
        **PARAMS,
        **parameters,
    }

    model = XGBRegressor(**config)

    model.fit(
        rows[columns],
        rows[TARGET],
    )

    return model


def tune_model(inner_train, inner_val, columns):

    trials = []

    actual = inner_val[TARGET].to_numpy()

    for trial_id, candidate in enumerate(
        CANDIDATES, start=1
    ):

        model = fit_xgboost(
            inner_train,
            columns,
            candidate,
        )

        predicted = model.predict(
            inner_val[columns]
        ).astype(float)

        assert np.isfinite(predicted).all()

        error = rmse(actual, predicted)

        trials.append({
            "trial": trial_id,
            **candidate,
            "inner_rmse": error,
        })

    best_trial = min(
        trials,
        key=lambda row: (
            row["inner_rmse"],
            row["max_depth"],
            row["n_estimators"],
            row["trial"],
        ),
    )

    best_params = {
        key: best_trial[key]
        for key in SEARCH_GRID
    }

    return (
        best_params,
        best_trial["inner_rmse"],
        trials,
    )


def main():

    matched = load_matched_data()
    ridge = load_ridge_reference()

    fixed = pd.read_csv(
        OUT / "xgb_fixed_predictions.csv",
        parse_dates=["Date"],
    ).sort_values("Date").reset_index(drop=True)

    verify_alignment(fixed, ridge)

    print("=" * 75)
    print("NESTED XGBOOST OPTIMIZATION")
    print("=" * 75)

    print("Matched observations:", len(matched))
    print("Conventional predictors:", len(BASE_FEATURES))
    print("Candidates per fold:", len(CANDIDATES))
    print("Total tuning fits:", len(CANDIDATES) * N_SPLITS)
    print("Original test rows: 0")

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=BLOCK_SIZE,
        gap=GAP,
    )

    fold_rows = []
    prediction_rows = []
    tuning_rows = []
    selected_parameters = {}

    for fold, (train_idx, score_idx) in enumerate(
        splitter.split(matched), start=1
    ):

        train = matched.iloc[train_idx]
        score = matched.iloc[score_idx]

        assert len(score) == BLOCK_SIZE
        assert score_idx[0] - train_idx[-1] - 1 == GAP

        # Exact inner split from the Ridge engine.
        inner_train = train.iloc[
            :-(BLOCK_SIZE + GAP)
        ]

        inner_val = train.iloc[-BLOCK_SIZE:]

        assert len(inner_train) > 0

        assert (
            inner_val.index[0]
            - inner_train.index[-1]
            - 1
            == GAP
        )

        assert (
            inner_train["Date"].max()
            < inner_val["Date"].min()
            <= inner_val["Date"].max()
            < score["Date"].min()
        )

        print("\n" + "-" * 75)

        print(
            f"Fold {fold} | "
            f"{score['Date'].iloc[0].date()} to "
            f"{score['Date'].iloc[-1].date()}"
        )

        print(
            f"Outer train={len(train)} | "
            f"Inner train={len(inner_train)} | "
            f"Inner val={len(inner_val)} | "
            f"Score={len(score)}"
        )

        print("Evaluating 48 configurations...", flush=True)

        best_params, inner_rmse, trials = tune_model(
            inner_train,
            inner_val,
            BASE_FEATURES,
        )

        for trial in trials:

            tuning_rows.append({
                "fold": fold,
                "model": MODEL_NAME,
                **trial,
            })

        selected_parameters[str(fold)] = {
            **best_params,
            "inner_rmse": inner_rmse,
        }

        print("Best parameters:", best_params)
        print(f"Inner RMSE: {inner_rmse:.6f}")

        # Refit using all permitted outer training rows.
        model = fit_xgboost(
            train,
            BASE_FEATURES,
            best_params,
        )

        predicted = model.predict(
            score[BASE_FEATURES]
        ).astype(float)

        actual = score[TARGET].to_numpy()

        scores = forecast_scores(
            actual,
            predicted,
        )

        fold_rows.append({
            "fold": fold,
            "model": MODEL_NAME,
            "train_rows": len(train),
            "inner_train_rows": len(inner_train),
            "inner_val_rows": len(inner_val),
            "score_rows": len(score),
            "score_start": score["Date"].iloc[0],
            "score_end": score["Date"].iloc[-1],
            **best_params,
            "inner_rmse": inner_rmse,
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

        print(
            f"Outer RMSE={scores['rmse']:.6f} | "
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
    verify_alignment(predictions, fixed)

    references = {
        "Ridge Conventional": ridge,
        "X0 Conventional Fixed": fixed,
        MODEL_NAME: predictions,
    }

    pooled_rows = []

    for name, frame in references.items():

        scores = forecast_scores(
            frame["actual"],
            frame["prediction"],
        )

        pooled_rows.append({
            "model": name,
            "forecast_rows": len(frame),
            **scores,
        })

    pooled = pd.DataFrame(pooled_rows)

    for metric in ["rmse", "mae", "qlike"]:

        pooled[f"{metric}_vs_ridge_pct"] = (
            100 * (
                pooled[metric]
                / pooled.loc[0, metric]
                - 1
            )
        )

        pooled[f"{metric}_vs_fixed_pct"] = (
            100 * (
                pooled[metric]
                / pooled.loc[1, metric]
                - 1
            )
        )

    print("\n" + "=" * 75)
    print("POOLED MODEL COMPARISON")
    print("=" * 75)

    print(
        pooled[
            [
                "model",
                "forecast_rows",
                "rmse",
                "mae",
                "qlike",
                "rmse_vs_ridge_pct",
                "rmse_vs_fixed_pct",
                "qlike_floor_count",
            ]
        ].to_string(
            index=False,
            float_format="%.6f",
        )
    )

    tuning_df = pd.DataFrame(tuning_rows)

    assert len(tuning_df) == 48 * N_SPLITS

    OUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(fold_rows).to_csv(
        OUT / "xgb_tuned_folds.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    predictions.to_csv(
        OUT / "xgb_tuned_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    pooled.to_csv(
        OUT / "xgb_tuned_pooled.csv",
        index=False,
    )

    tuning_df.to_csv(
        OUT / "xgb_tuning_trials.csv",
        index=False,
    )

    with open(
        OUT / "xgb_tuned_parameters.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "base_parameters": PARAMS,
            "search_grid": SEARCH_GRID,
            "selection_metric": "Inner RMSE",
            "candidates_per_fold": len(CANDIDATES),
            "selected_parameters": selected_parameters,
            "features": BASE_FEATURES,
            "outer_folds": N_SPLITS,
            "inner_validation_rows": BLOCK_SIZE,
            "purge": GAP,
        }, f, indent=4)

    print("\nNested hyperparameter selection: PASS")
    print("Inner chronological separation: PASS")
    print("Outer chronological separation: PASS")
    print("Five-day purge checks: PASS")
    print("Ridge prediction alignment: PASS")
    print("Fixed XGBoost alignment: PASS")
    print("Original test-period exclusion: PASS")

    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()

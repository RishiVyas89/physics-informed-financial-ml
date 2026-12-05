"""Compare conventional Ridge with three sets of rolling Hurst features."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import rmse


DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data" / "processed" / "ml_dataset_v1_hurst.csv"
)

BASE_FEATURES = [
    "r", "r_lag1", "r_lag2", "abs_r",
    "RV5_past", "RV22_past", "sigma20", "M10",
]
SIGNED_HURST = ["hurst_r_252", "hurst_r_504"]
ABSOLUTE_HURST = ["hurst_abs_r_252", "hurst_abs_r_504"]
TARGET = "RV5_target"

FEATURE_SETS = {
    "E0 Conventional": BASE_FEATURES,
    "E1 All Hurst": BASE_FEATURES + SIGNED_HURST + ABSOLUTE_HURST,
    "Signed Hurst": BASE_FEATURES + SIGNED_HURST,
    "Absolute Hurst": BASE_FEATURES + ABSOLUTE_HURST,
}
BASELINE = "E0 Conventional"
ALPHAS = [1e-3, 1e-2, 0.1, 1, 10, 100, 1e3, 1e4]
GAP = 5
BLOCK_SIZE = 252


def fit_ridge(rows, columns, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(rows[columns], rows[TARGET])


def main():
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    # Use the same eligible dates for every feature set.
    matched = (
        df.loc[df["split"].isin(["train", "val"])]
        .dropna(subset=FEATURE_SETS["E1 All Hurst"] + [TARGET])
        .sort_values("Date")
    )
    print(f"Matched development rows: {len(matched)}")

    folds = TimeSeriesSplit(n_splits=4, test_size=BLOCK_SIZE, gap=GAP)
    pooled_actual = []
    pooled_predictions = {name: [] for name in FEATURE_SETS}

    for fold, (train_idx, score_idx) in enumerate(folds.split(matched), start=1):
        train = matched.iloc[train_idx]
        score = matched.iloc[score_idx]
        inner_train = train.iloc[: -(BLOCK_SIZE + GAP)]
        inner_val = train.iloc[-BLOCK_SIZE:]
        pooled_actual.extend(score[TARGET])

        print(f"\nFold {fold} | {score['Date'].iloc[0].date()} "
              f"to {score['Date'].iloc[-1].date()}")

        for name, columns in FEATURE_SETS.items():
            # Select alpha inside the training period, then refit on that period.
            tuning_errors = {}
            for alpha in ALPHAS:
                model = fit_ridge(inner_train, columns, alpha)
                prediction = model.predict(inner_val[columns])
                tuning_errors[alpha] = rmse(inner_val[TARGET], prediction)

            best_alpha = min(tuning_errors, key=tuning_errors.get)
            model = fit_ridge(train, columns, best_alpha)
            prediction = model.predict(score[columns])
            pooled_predictions[name].extend(prediction)

            fold_rmse = rmse(score[TARGET], prediction)
            print(f"  {name:<18} alpha={best_alpha:>6g}  RMSE={fold_rmse:.6f}")

    print(f"\nPooled results across {len(pooled_actual)} forecast dates")
    baseline_rmse = rmse(pooled_actual, pooled_predictions[BASELINE])
    for name, predictions in pooled_predictions.items():
        pooled_rmse = rmse(pooled_actual, predictions)
        change = 100 * (pooled_rmse / baseline_rmse - 1)
        print(f"  {name:<18} RMSE={pooled_rmse:.6f}  vs E0={change:+.2f}%")


if __name__ == "__main__":
    main()
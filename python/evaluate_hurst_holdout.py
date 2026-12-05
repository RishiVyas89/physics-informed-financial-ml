"""Compare conventional Ridge and absolute-return Hurst Ridge on the test split."""

import numpy as np
import pandas as pd

from metrics import diebold_mariano, mae, qlike, rmse
from walk_forward_hurst import (
    ABSOLUTE_HURST,
    ALPHAS,
    BASE_FEATURES,
    DATA_FILE,
    TARGET,
    fit_ridge,
)


def main():
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"]).sort_values("Date")
    feature_sets = {
        "Conventional": BASE_FEATURES,
        "Absolute Hurst": BASE_FEATURES + ABSOLUTE_HURST,
    }

    # Use identical dates for both models and exclude the purged rows.
    required = BASE_FEATURES + ABSOLUTE_HURST + [TARGET]
    matched = df.dropna(subset=required)
    train = matched.loc[matched["split"] == "train"]
    val = matched.loc[matched["split"] == "val"]
    test = matched.loc[matched["split"] == "test"]
    development = pd.concat([train, val])

    counts = (len(train), len(val), len(test))
    if counts != (1947, 556, 750):
        raise ValueError(f"Unexpected train, validation, and test counts: {counts}")

    actual = test[TARGET].to_numpy()
    predictions = {}

    print(f"Matched rows: train={len(train)}, val={len(val)}, test={len(test)}")
    print(f"Test dates: {test['Date'].min().date()} to {test['Date'].max().date()}")
    print(f"\n{'Model':<18} {'Alpha':>8} {'RMSE':>10} {'MAE':>10} {'QLIKE':>10}")

    for name, columns in feature_sets.items():
        # Select alpha on validation, then refit on train plus validation.
        validation_errors = {}
        for alpha in ALPHAS:
            model = fit_ridge(train, columns, alpha)
            validation_errors[alpha] = rmse(val[TARGET], model.predict(val[columns]))

        best_alpha = min(validation_errors, key=validation_errors.get)
        model = fit_ridge(development, columns, best_alpha)
        prediction = model.predict(test[columns])

        if not np.isfinite(prediction).all():
            raise ValueError(f"{name} returned non-finite forecasts.")
        predictions[name] = prediction

        nonpositive = int((prediction <= 0).sum())
        qlike_text = (
            f"{qlike(actual, prediction):.6f}"
            if nonpositive == 0
            else f"n/a ({nonpositive} <= 0)"
        )
        print(
            f"{name:<18} {best_alpha:8g} {rmse(actual, prediction):10.6f} "
            f"{mae(actual, prediction):10.6f} {qlike_text:>10}"
        )

    conventional = predictions["Conventional"]
    absolute_hurst = predictions["Absolute Hurst"]
    qlike_available = (
        (actual > 0).all()
        and (conventional > 0).all()
        and (absolute_hurst > 0).all()
    )

    print("\nPaired Diebold–Mariano tests (Hurst loss minus conventional loss)")
    for loss in ("MSE", "MAE", "QLIKE"):
        if loss == "QLIKE" and not qlike_available:
            print("Paired QLIKE: unavailable because QLIKE needs positive values.")
            continue

        result = diebold_mariano(
            actual, absolute_hurst, conventional, loss=loss, horizon=5
        )
        print(f"Paired {loss}: {result}")


if __name__ == "__main__":
    main()
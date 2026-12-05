"""Build the baseline dataset augmented with four rolling DFA Hurst features."""

from pathlib import Path

import numpy as np
import pandas as pd

from hurst_dfa import hurst


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "SP500_2011_2026.csv"
BASELINE_FILE = ROOT / "data" / "processed" / "ml_dataset_v1.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "ml_dataset_v1_hurst.csv"


def main():
    raw = pd.read_csv(RAW_FILE, parse_dates=["Date"])
    baseline = pd.read_csv(BASELINE_FILE, parse_dates=["Date"])
    close = raw.set_index("Date")["Close"]

    dates = close.index
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Raw prices must have unique, chronological dates.")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")

    returns = np.log(close).diff()
    if not baseline["Date"].isin(dates).all():
        raise ValueError("Some baseline dates are missing from the raw price history.")
    np.testing.assert_allclose(
        returns.loc[baseline["Date"]].to_numpy(),
        baseline["r"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )

    features = pd.DataFrame(index=dates)
    for name, series in {"r": returns, "abs_r": returns.abs()}.items():
        for window in (252, 504):
            column = f"hurst_{name}_{window}"
            values = series.rolling(window).apply(hurst, raw=True)
            if not values.iloc[:window].isna().all():
                raise ValueError(f"{column}: estimate before the full lookback.")
            if not np.isfinite(values.iloc[window:]).all():
                raise ValueError(f"{column}: invalid estimate after warm-up.")
            features[column] = values

    augmented = baseline.merge(
        features.reset_index(), on="Date", how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(augmented[baseline.columns], baseline)

    complete = augmented[features.columns].notna().all(axis=1)
    print(f"Baseline rows: {len(baseline)} | Augmented rows: {len(augmented)}")
    first_date = augmented.loc[complete, "Date"].min()
    print(f"First date with all four Hurst features: {first_date.date()}")
    print(augmented.loc[complete, "split"].value_counts().to_string())

    augmented.to_csv(OUTPUT_FILE, index=False, date_format="%Y-%m-%d")
    print(f"Saved {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
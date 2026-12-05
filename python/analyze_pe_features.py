
"""Training-only exploratory analysis of permutation entropy."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "ml_dataset_v1_pe_dev.csv"
)

TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================
# 1. Load training data only
# ==============================================

df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

assert "test" not in df["split"].unique()

pe_columns = [
    c for c in df.columns if c.startswith("pe_")
]

assert len(pe_columns) == 8

train = (
    df.loc[df["split"].eq("train")]
    .dropna(subset=pe_columns + ["RV5_target"])
    .copy()
)

assert len(train) == 1946
assert train["Date"].max() == pd.Timestamp("2020-12-24")

print("=" * 70)
print("TRAINING-ONLY ENTROPY ANALYSIS")
print("=" * 70)

print("Rows:", len(train))
print("Start:", train["Date"].min().date())
print("End:", train["Date"].max().date())


# ==============================================
# 2. White-noise benchmark comparison
# ==============================================

synthetic = pd.read_csv(
    TABLE_DIR / "pe_finite_sample_bias.csv"
)

rows = []

for name in ["r", "abs_r"]:
    for window in [252, 504]:
        for order in [3, 4]:

            col = f"pe_{name}_{window}_m{order}"

            benchmark = synthetic.loc[
                synthetic["window"].eq(window)
                & synthetic["order"].eq(order)
            ].iloc[0]

            rows.append({
                "feature": col,
                "market_mean": train[col].mean(),
                "market_std": train[col].std(),
                "noise_mean": benchmark["mean_PE"],
                "noise_std": benchmark["std_PE"],
                "market_minus_noise": (
                    train[col].mean()
                    - benchmark["mean_PE"]
                ),
                "fraction_below_noise_q05": (
                    train[col] < benchmark["q05"]
                ).mean(),
            })

benchmark_df = pd.DataFrame(rows)

print("\nWHITE-NOISE BENCHMARK COMPARISON")
print("=" * 70)

print(
    benchmark_df.to_string(
        index=False, float_format="%.6f"
    )
)

benchmark_df.to_csv(
    TABLE_DIR / "pe_noise_comparison_train.csv",
    index=False
)


# ==============================================
# 3. Entropy time-series visualization
# ==============================================

fig, axes = plt.subplots(
    2, 2, figsize=(15, 9), sharex=True
)

for ax, (window, order) in zip(
    axes.flat,
    [(252, 3), (252, 4), (504, 3), (504, 4)]
):

    signed = f"pe_r_{window}_m{order}"
    absolute = f"pe_abs_r_{window}_m{order}"

    benchmark = synthetic.loc[
        synthetic["window"].eq(window)
        & synthetic["order"].eq(order)
    ].iloc[0]

    ax.plot(
        train["Date"], train[signed],
        label="Signed returns", linewidth=1
    )

    ax.plot(
        train["Date"], train[absolute],
        label="Absolute returns", linewidth=1
    )

    ax.axhline(
        benchmark["mean_PE"],
        color="black",
        linestyle="--",
        label="White-noise mean"
    )

    ax.axhspan(
        benchmark["q05"],
        benchmark["q95"],
        color="gray",
        alpha=0.12,
        label="White-noise 90% reference interval"
    )

    ax.set_title(f"Window={window}, m={order}")
    ax.set_ylabel("Normalized PE")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

fig.suptitle(
    "Rolling Permutation Entropy: S&P 500 Training Period",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "pe_rolling_dynamics_train.png",
    dpi=200, bbox_inches="tight"
)

plt.close(fig)


# ==============================================
# 4. Feature redundancy
# ==============================================

pearson = train[pe_columns].corr(method="pearson")
spearman = train[pe_columns].corr(method="spearman")

pearson.to_csv(
    TABLE_DIR / "pe_pearson_correlation_train.csv"
)

spearman.to_csv(
    TABLE_DIR / "pe_spearman_correlation_train.csv"
)

fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(
    spearman.to_numpy(),
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(pe_columns)))
ax.set_yticks(range(len(pe_columns)))

ax.set_xticklabels(
    pe_columns, rotation=45, ha="right"
)

ax.set_yticklabels(pe_columns)

for i in range(len(pe_columns)):
    for j in range(len(pe_columns)):
        value = spearman.iloc[i, j]

        ax.text(
            j, i, f"{value:.2f}",
            ha="center", va="center",
            fontsize=9
        )

fig.colorbar(im, ax=ax)
ax.set_title("Permutation Entropy Feature Correlations")

fig.tight_layout()

fig.savefig(
    FIG_DIR / "pe_correlation_heatmap_train.png",
    dpi=200, bbox_inches="tight"
)

plt.close(fig)


# ==============================================
# 5. Preliminary volatility relationships
# ==============================================

comparison_columns = [
    "RV5_past",
    "RV22_past",
    "sigma20",
    "RV5_target",
]

rows = []

for feature in pe_columns:
    row = {"feature": feature}

    for target in comparison_columns:

        row[f"pearson_{target}"] = (
            train[feature].corr(
                train[target], method="pearson"
            )
        )

        row[f"spearman_{target}"] = (
            train[feature].corr(
                train[target], method="spearman"
            )
        )

    rows.append(row)

vol_corr = pd.DataFrame(rows)

vol_corr.to_csv(
    TABLE_DIR / "pe_volatility_relationships_train.csv",
    index=False
)

print("\nPRELIMINARY VOLATILITY RELATIONSHIPS")
print("=" * 70)

print(
    vol_corr[
        [
            "feature",
            "pearson_RV5_past",
            "pearson_RV22_past",
            "pearson_RV5_target",
            "spearman_RV5_target",
        ]
    ].to_string(
        index=False, float_format="%.6f"
    )
)


# ==============================================
# 6. COVID-19 stress-period case study
# ==============================================

periods = {
    "Pre-COVID": ("2019-01-01", "2019-12-31"),
    "COVID shock": ("2020-02-20", "2020-04-30"),
    "Post-shock": ("2020-05-01", "2020-12-24"),
}

rows = []

for name, (start, end) in periods.items():

    subset = train.loc[
        train["Date"].between(start, end)
    ]

    row = {
        "period": name,
        "rows": len(subset),
        "mean_RV5_past": subset["RV5_past"].mean(),
    }

    row.update(subset[pe_columns].mean().to_dict())

    rows.append(row)

regimes = pd.DataFrame(rows)

print("\nCOVID-19 STRESS-PERIOD CASE STUDY")
print("=" * 70)

print(
    regimes.to_string(
        index=False, float_format="%.6f"
    )
)

regimes.to_csv(
    TABLE_DIR / "pe_covid_case_study_train.csv",
    index=False
)


print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("Training rows:", len(train))
print("Validation rows analysed: 0")
print("Test rows analysed: 0")

print("\nFigures saved to:", FIG_DIR)
print("Tables saved to:", TABLE_DIR)

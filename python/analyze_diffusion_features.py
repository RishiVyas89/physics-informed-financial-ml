
"""Training-only analysis of financial diffusion scaling."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "ml_dataset_v1_all_physics_dev.csv"
)

TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================
# 1. Isolate complete training observations
# ==============================================

df = pd.read_csv(
    DATA_FILE, parse_dates=["Date"]
)

assert df.shape == (2990, 28)
assert "test" not in df["split"].unique()

diff_columns = [
    c for c in df.columns
    if c.startswith("diff_")
]

hurst_columns = [
    c for c in df.columns
    if c.startswith("hurst_")
]

pe_columns = [
    c for c in df.columns
    if c.startswith("pe_")
]

physics_columns = (
    hurst_columns + pe_columns + diff_columns
)

assert len(diff_columns) == 4
assert len(physics_columns) == 16

train = (
    df.loc[df["split"].eq("train")]
    .dropna(
        subset=physics_columns + ["RV5_target"]
    )
    .copy()
)

assert len(train) == 1946

assert train["Date"].max() == pd.Timestamp(
    "2020-12-24"
)

print("=" * 75)
print("TRAINING-ONLY DIFFUSION ANALYSIS")
print("=" * 75)

print("Rows:", len(train))
print("Start:", train["Date"].min().date())
print("End:", train["Date"].max().date())


# ==============================================
# 2. Synthetic Brownian benchmark comparison
# ==============================================

synthetic = pd.read_csv(
    TABLE_DIR / "diffusion_scale_selection.csv"
)

rows = []

for window in [252, 504]:

    for variant in ["raw", "centered"]:

        column = f"diff_{variant}_{window}"

        benchmark = synthetic.loc[
            synthetic["window"].eq(window)
            & synthetic["H"].eq(0.5)
            & synthetic["scale_grid"].eq("short")
            & synthetic["variant"].eq(variant)
        ].iloc[0]

        rows.append({
            "feature": column,
            "market_mean": train[column].mean(),
            "market_std": train[column].std(),
            "brownian_mean":
                benchmark["mean_alpha"],
            "brownian_std":
                benchmark["std_alpha"],
            "market_minus_brownian":
                train[column].mean()
                - benchmark["mean_alpha"],
            "fraction_below_one":
                (train[column] < 1).mean(),
            "fraction_below_brownian_q05":
                (
                    train[column]
                    < benchmark["q05"]
                ).mean(),
        })

benchmark_df = pd.DataFrame(rows)

print("\nBROWNIAN BENCHMARK COMPARISON")
print("=" * 75)

print(
    benchmark_df.to_string(
        index=False,
        float_format="%.6f",
    )
)

benchmark_df.to_csv(
    TABLE_DIR
    / "diffusion_brownian_comparison_train.csv",
    index=False,
)


# ==============================================
# 3. Compare MSD exponent against 2H from DFA
# ==============================================

rows = []

for window in [252, 504]:

    h = train[f"hurst_r_{window}"]
    twice_h = 2 * h

    for variant in ["raw", "centered"]:

        column = f"diff_{variant}_{window}"

        alpha = train[column]

        difference = alpha - twice_h

        rows.append({
            "window": window,
            "variant": variant,
            "mean_alpha": alpha.mean(),
            "mean_2H": twice_h.mean(),
            "mean_difference": difference.mean(),
            "mean_absolute_difference":
                difference.abs().mean(),
            "rmse_difference":
                np.sqrt(np.mean(difference ** 2)),
            "pearson":
                alpha.corr(twice_h),
            "spearman":
                alpha.corr(
                    twice_h, method="spearman"
                ),
        })

alpha_hurst = pd.DataFrame(rows)

print("\nDIFFUSION EXPONENT VS TWICE DFA HURST")
print("=" * 75)

print(
    alpha_hurst.to_string(
        index=False,
        float_format="%.6f",
    )
)

alpha_hurst.to_csv(
    TABLE_DIR
    / "diffusion_hurst_comparison_train.csv",
    index=False,
)


# ==============================================
# 4. Rolling dynamics visualization
# ==============================================

fig, axes = plt.subplots(
    2, 1, figsize=(14, 9), sharex=True
)

for ax, window in zip(axes, [252, 504]):

    ax.plot(
        train["Date"],
        train[f"diff_raw_{window}"],
        label="Raw MSD alpha",
        linewidth=1.2,
    )

    ax.plot(
        train["Date"],
        train[f"diff_centered_{window}"],
        label="Centered MSD alpha",
        linewidth=1.2,
    )

    ax.plot(
        train["Date"],
        2 * train[f"hurst_r_{window}"],
        label="2 x DFA Hurst",
        linewidth=1,
        alpha=0.8,
    )

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        label="Normal diffusion",
    )

    ax.set_title(f"Rolling window: {window} days")
    ax.set_ylabel("Scaling exponent")
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "S&P 500 Diffusion Scaling and DFA Hurst"
)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "diffusion_rolling_dynamics_train.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ==============================================
# 5. Scatter comparison of alpha vs 2H
# ==============================================

fig, axes = plt.subplots(
    2, 2, figsize=(12, 10)
)

configurations = [
    (252, "raw"),
    (252, "centered"),
    (504, "raw"),
    (504, "centered"),
]

for ax, (window, variant) in zip(
    axes.flat, configurations
):

    x = 2 * train[f"hurst_r_{window}"]
    y = train[f"diff_{variant}_{window}"]

    ax.scatter(
        x, y,
        s=10,
        alpha=0.25,
    )

    lower = min(x.min(), y.min())
    upper = max(x.max(), y.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="black",
        label="alpha = 2H",
    )

    ax.set_title(
        f"{window} days | {variant} MSD"
    )

    ax.set_xlabel("2 x DFA Hurst")
    ax.set_ylabel("Diffusion alpha")
    ax.grid(alpha=0.2)
    ax.legend()

fig.tight_layout()

fig.savefig(
    FIG_DIR / "diffusion_hurst_scatter_train.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ==============================================
# 6. Volatility relationships
# ==============================================

comparison_columns = [
    "RV5_past",
    "RV22_past",
    "sigma20",
    "RV5_target",
]

rows = []

for feature in diff_columns:

    row = {"feature": feature}

    for target in comparison_columns:

        row[f"pearson_{target}"] = (
            train[feature].corr(train[target])
        )

        row[f"spearman_{target}"] = (
            train[feature].corr(
                train[target],
                method="spearman",
            )
        )

    rows.append(row)

vol_corr = pd.DataFrame(rows)

print("\nDIFFUSION AND VOLATILITY RELATIONSHIPS")
print("=" * 75)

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
        index=False,
        float_format="%.6f",
    )
)

vol_corr.to_csv(
    TABLE_DIR
    / "diffusion_volatility_relationships_train.csv",
    index=False,
)


# ==============================================
# 7. Physics feature redundancy
# ==============================================

corr = train[physics_columns].corr(
    method="spearman"
)

corr.to_csv(
    TABLE_DIR
    / "all_physics_spearman_train.csv"
)

print("\nSTRONGEST PHYSICS FEATURE RELATIONSHIPS")
print("=" * 75)

for feature in diff_columns:

    relationships = (
        corr.loc[feature, hurst_columns + pe_columns]
        .sort_values(
            key=lambda x: x.abs(),
            ascending=False,
        )
        .head(3)
    )

    print(f"\n{feature}")

    print(
        relationships.to_string(
            float_format="%.6f"
        )
    )

fig, ax = plt.subplots(figsize=(15, 13))

im = ax.imshow(
    corr.to_numpy(),
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)

ax.set_xticks(range(len(physics_columns)))
ax.set_yticks(range(len(physics_columns)))

ax.set_xticklabels(
    physics_columns,
    rotation=60,
    ha="right",
)

ax.set_yticklabels(physics_columns)

for i in range(len(physics_columns)):

    for j in range(len(physics_columns)):

        ax.text(
            j, i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7,
        )

fig.colorbar(im, ax=ax)

ax.set_title(
    "Spearman Correlations Across All Physics Features"
)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "all_physics_correlation_train.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ==============================================
# 8. COVID stress-period comparison
# ==============================================

periods = {
    "Pre-COVID": (
        "2019-01-01", "2019-12-31"
    ),
    "COVID shock": (
        "2020-02-20", "2020-04-30"
    ),
    "Post-shock": (
        "2020-05-01", "2020-12-24"
    ),
}

rows = []

for name, (start, end) in periods.items():

    subset = train.loc[
        train["Date"].between(start, end)
    ]

    row = {
        "period": name,
        "rows": len(subset),
        "mean_RV5_past":
            subset["RV5_past"].mean(),
    }

    row.update(
        subset[diff_columns].mean().to_dict()
    )

    for window in [252, 504]:

        row[f"mean_2H_{window}"] = (
            2 * subset[
                f"hurst_r_{window}"
            ].mean()
        )

    rows.append(row)

regimes = pd.DataFrame(rows)

print("\nCOVID-19 DIFFUSION CASE STUDY")
print("=" * 75)

print(
    regimes.to_string(
        index=False,
        float_format="%.6f",
    )
)

regimes.to_csv(
    TABLE_DIR
    / "diffusion_covid_case_study_train.csv",
    index=False,
)


# ==============================================
# 9. Final checks
# ==============================================

assert train["split"].eq("train").all()

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)

print("Training rows:", len(train))
print("Validation rows analysed: 0")
print("Test rows analysed: 0")

print("Tables saved to:", TABLE_DIR)
print("Figures saved to:", FIG_DIR)

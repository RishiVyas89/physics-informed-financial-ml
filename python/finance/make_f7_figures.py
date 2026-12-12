"""F7 figures from aggregate tables only (f7_leaderboard.csv, f7_folds.csv, f7_regimes.csv). No dates, no per-origin data.

Run in the original .venv (matplotlib); .venv-finance has no plotting library and is not modified.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"
FIG = ROOT / "results" / "figures" / "finance"
FIN_C, ML_C = "#1f5fa8", "#c0661c"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def main():
    lb = pd.read_csv(TAB / "f7_leaderboard.csv")
    folds = pd.read_csv(TAB / "f7_folds.csv")
    reg = pd.read_csv(TAB / "f7_regimes.csv")
    panel = lb[lb.panel].copy()

    # 1. pooled losses, panel (D4/controlled/L5 QLIKE is off-scale: drawn clipped and labelled)
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
    order = panel.sort_values("qlike").model_id.tolist()
    for ax, c in zip(axes, ("rmse", "mae", "qlike")):
        v = panel.set_index("model_id").loc[order]
        cap = 1.6 if c == "qlike" else None
        vals = v[c].clip(upper=cap) if cap else v[c]
        ax.barh(range(len(v)), vals, color=[FIN_C if s == "finance" else ML_C for s in v.stream])
        if cap:
            for i, (m, x) in enumerate(v[c].items()):
                if x > cap:
                    ax.text(cap, i, f" {x:,.0f} (floor hit)", va="center", fontsize=7)
        ax.set_title(f"pooled {c.upper()} (1,008 origins)")
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=FIN_C), plt.Rectangle((0, 0), 1, 1, color=ML_C)],
               labels=["finance (primary variance mapping)", "ML (direct volatility forecast)"], loc="lower center", ncol=2)
    fig.suptitle("F7 representative panel: pooled five-session volatility losses (descriptive; lower is better)")
    save(fig, "f7_1_panel_pooled_losses")

    # 2. per-fold QLIKE, panel without the floor-hit model
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in order:
        if m == "D4/controlled/L5":
            continue
        f = folds[folds.model_id == m].sort_values("fold")
        fin = panel.set_index("model_id").loc[m, "stream"] == "finance"
        ax.plot(f.fold, f.qlike, marker="o", color=FIN_C if fin else ML_C, alpha=0.75, lw=1.2)
        ax.text(4.05, f.qlike.iloc[-1], m, fontsize=6, va="center")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("outer fold")
    ax.set_ylabel("QLIKE")
    ax.set_yscale("log")
    ax.set_title("Per-fold QLIKE, representative panel (D4/controlled/L5 omitted: floor hit)")
    save(fig, "f7_2_panel_fold_qlike")

    # 3. regime x model QLIKE rank among all 91
    subsets = ["low", "medium", "high", "retrospective_extreme", "retrospective_other"]
    mat = reg[reg.model_id.isin(order)].pivot(index="model_id", columns="subset", values="qlike_rank").loc[order, subsets]
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(mat.to_numpy(), cmap="viridis_r", aspect="auto", vmin=1, vmax=91)
    for (i, j), v in np.ndenumerate(mat.to_numpy()):
        ax.text(j, i, int(v), ha="center", va="center", fontsize=7, color="white" if v > 45 else "black")
    ax.set_xticks(range(len(subsets)), ["low", "medium", "high", "extreme\n(retro.)", "other\n(retro.)"])
    ax.set_yticks(range(len(order)), order, fontsize=8)
    fig.colorbar(im, ax=ax, label="QLIKE rank among 91 models (1 = lowest)")
    ax.set_title("QLIKE rank by regime (observable: low/medium/high; retrospective: extreme/other)")
    save(fig, "f7_3_panel_regime_qlike_rank")
    print("figures written")


if __name__ == "__main__":
    main()

"""Render aggregate D1 figures from the audited tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"results/tables/deep_learning"
METRICS=["rmse","mae","qlike"]
COLORS=["#345995","#158079","#8463a0","#b74628"]


def read(name):
    return pd.read_csv(OUT/f"d1_{name}.csv")


def export(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/f"d1_{name}.png",dpi=300,bbox_inches="tight")
    fig.savefig(OUT/f"d1_{name}.pdf",bbox_inches="tight")
    plt.close(fig)


def scores():
    for table,xlabel in [("pooled_scores",None),("fold_scores","fold"),("regimes","regime"),("seed_scores","seed")]:
        df=read(table)
        fig,axes=plt.subplots(1,3,figsize=(11,3.3))
        for col,ax in zip(METRICS,axes):
            if xlabel is None:
                ax.bar(df.model,df[col],color=COLORS)
                ax.tick_params(axis="x",rotation=25)
            elif xlabel=="seed":
                subset=df[df.fold==0]
                ax.scatter(subset.seed.astype(str),subset[col],color=COLORS[0])
                score=read("pooled_scores").query("model=='MLP'")[col].item()
                ax.axhline(score,c=COLORS[-1],label="Five-seed ensemble")
                ax.tick_params(axis="x",rotation=25)
            else:
                if xlabel=="regime":
                    df=df[df.regime!="all"]
                for color,(model,g) in zip(COLORS,df.groupby("model",sort=False)):
                    ax.plot(g[xlabel].astype(str),g[col],marker="o",label=model,color=color)
            ax.set_ylabel(col.upper())
            ax.grid(axis="y",alpha=.18)
        if xlabel:
            axes[-1].legend(fontsize=7)
        export(fig,table+"_figure")


def fits():
    chosen=json.loads((OUT/"d1_selected_parameters.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    names=list(chosen)
    epoch=np.array([chosen[f]["epochs"] for f in names])
    axes[0].imshow(epoch,aspect="auto",cmap="Blues",vmin=0,vmax=200)
    for i,j in np.ndindex(epoch.shape):
        axes[0].text(j,i,str(epoch[i,j]),ha="center",va="center",color="white" if epoch[i,j]>125 else "black")
    axes[0].set_xticks(range(5),["42","123","2026","31415","27182"])
    axes[0].set_yticks(range(4),names)
    axes[0].set(xlabel="Seed",ylabel="Fold",title="Selected epoch counts")
    axes[1].axis("off")
    rows=[]
    for f in names:
        g=chosen[f]["winner"]
        rows.append([f,str(g["hidden"]),str(g["lr"]),str(g["weight_decay"]),str(g["dropout"])])
    table=axes[1].table(cellText=rows,colLabels=["Fold","Hidden","LR","Decay","Dropout"],loc="center")
    table.scale(1,1.5)
    export(fig,"selection")
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for color,(f,g) in zip(COLORS,read("representative_curves").groupby("fold")):
        axes[0].plot(g.epoch,g.train_scaled_mse,label=f"Fold {f}",color=color)
        axes[1].plot(g.epoch,g.validation_rmse,color=color)
    axes[0].set(ylabel="Scaled training MSE",yscale="log")
    axes[1].set(ylabel="Validation RMSE")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend()
    export(fig,"curves")


def intervals():
    data=read("bootstrap")
    fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=True)
    labels=[]
    for col,ax in zip(METRICS,axes):
        g=data[data.metric==col].reset_index(drop=True)
        labels=[f"{r.reference} · {r.block}" for r in g.itertuples()]
        ax.hlines(np.arange(len(g)),g.lower,g.upper,color=COLORS[0],linewidth=2)
        ax.axvline(0,color="#555555",linestyle="--")
        ax.set_xlabel(f"MLP minus reference {col.upper()}")
    axes[0].set_yticks(np.arange(len(labels)),labels)
    axes[0].invert_yaxis()
    export(fig,"bootstrap_figure")


if __name__=="__main__":
    scores()
    fits()
    intervals()

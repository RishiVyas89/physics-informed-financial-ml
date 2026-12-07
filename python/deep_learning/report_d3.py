"""Render scientific summaries from audited aggregate tables only."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_d3 import OUT

METRICS=["rmse","mae","qlike"]
LABELS=["RMSE","MAE","Variance QLIKE"]


def read(name):
    return pd.read_csv(OUT/f"d3_{name}.csv")


def table(frame):
    def cell(x):
        return format(x,".7g") if isinstance(x,float) else str(x)
    return "\n".join(["| "+" | ".join(frame.columns)+" |","|"+"---|"*len(frame.columns),
                      *["| "+" | ".join(map(cell,row))+" |" for row in frame.itertuples(index=False,name=None)]])


def figures(scores,folds,intervals):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"figure.facecolor":"white"})
    colors=["#5c6670","#878c91","#a6aaad","#487985","#184b69","#b56934"]
    fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout="constrained")
    for ax,k,title in zip(axes,METRICS,LABELS,strict=True):
        ax.barh(scores.model,scores[k],color=colors)
        ax.invert_yaxis()
        ax.set_xlabel(title)
    def save(fig,name):
        for ext in ("pdf","png"):
            fig.savefig(OUT/f"d3_{name}.{ext}",dpi=240,bbox_inches="tight")
        plt.close(fig)
    save(fig,"pooled_figure")
    fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
    for ax,k,title in zip(axes,METRICS,LABELS,strict=True):
        for (label,group),color in zip(folds.groupby("model",sort=False),colors,strict=True):
            ax.plot(group.fold,group[k],marker="o",ms=3,label=label,color=color)
        ax.set(xlabel="Scoring fold",ylabel=title,xticks=[1,2,3,4])
    axes[-1].legend(fontsize=7)
    save(fig,"fold_figure")
    fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout="constrained")
    for ax,k,title in zip(axes,METRICS,LABELS,strict=True):
        for (length,group),offset,color in zip(intervals[intervals.metric==k].groupby("block"),
                                                [-.2,0,.2],colors[3:],strict=True):
            ax.hlines(np.arange(len(group))+offset,group.lower,group.upper,color=color,lw=2,label=str(length))
        ax.set_yticks(range(4),intervals.reference.unique())
        ax.axvline(0,color="#606060",ls=":",lw=.8)
        ax.set_xlabel(title+" difference")
    axes[-1].legend(title="Block sessions",fontsize=7)
    save(fig,"bootstrap_figure")


def main():
    scores,folds,delta,tests,ci,regimes,seeds,spread,trials,selected=map(read,
        ["pooled","folds","percent_differences","dm","bootstrap","regimes","seeds","dispersion","trials","selected"])
    figures(scores,folds,ci)
    sig=tests[tests.p_holm<.05]
    extremes=regimes[regimes.regime=="extreme"]
    behavior=trials[trials.phase=="inner"].groupby("model").agg(
        inner_fits=("id","size"),median_best_epoch=("best_epoch","median"),
        median_stop=("stop_epoch","median"),overfit_flags=("overfit","sum")).reset_index()
    summary=seeds[seeds.fold==0].groupby("model")[METRICS].agg(["min","max","std"])
    summary.columns=["_".join(c) for c in summary.columns]
    better=lambda col:", ".join(delta.loc[(delta.model=="LSTM")&(delta[col]<0),"reference"]) or "none"
    fold_pair=folds.pivot(index="fold",columns="model",values="rmse")
    ci_negative=ci.loc[ci.upper<0,["reference","metric","block","lower","upper"]]
    sections=[
        "# D3 conventional sequence forecasting",
        "All models were compared on the same 1,008 out-of-fold development forecasts. Lower values are favorable. The LSTM uses five raw original-unit seed forecasts per origin.",
        "## Pooled scores",table(scores.drop(columns="fold")),
        "## Percentage differences","Entries give 100 × (model / reference − 1).",table(delta),
        f"The LSTM had lower RMSE against {better('rmse')}, lower MAE against {better('mae')} and lower QLIKE against {better('qlike')}. The flattened model inherited the LSTM winner and had its own stopping epochs. Its unequal capacity in three of four architecture pairs and limited tuning prevent a causal interpretation of recurrence.",
        "## Selected settings","Epoch lists follow seeds 42, 123, 2026, 31415 and 27182. Hidden denotes the recurrent hidden size used to identify the architecture pair. Flat widths are given in the D3-A design.",table(selected),
        "## Four scoring folds",table(folds),
        f"The LSTM had lower RMSE than the control in {sum(fold_pair.LSTM<fold_pair.Flat)} of four folds. The larger errors in fold 1 reversed that ordering in pooled RMSE. Pooling averages squared errors across individual origins before taking the square root.",
        "## Statistical inference",
        f"The global Holm family contains 48 tests. {len(sig)} passed 5% ({sum(sig.mean_difference<0)} favoring LSTM and {sum(sig.mean_difference>0)} favoring a historical reference). The minimum raw p-value was {tests.p.min():.6g} and the minimum adjusted p-value was {tests.p_holm.min():.6g}. Positive loss differences favor the reference. These tests concern repeated development-stage comparisons.",
        table(sig[["reference","loss","lag","mean_difference","p","p_holm"]]) if len(sig) else "No adjusted test crossed 0.05.",
        f"Of 36 paired pointwise 95% bootstrap intervals conditional on fitted forecasts, {sum(ci.upper<0)} lay entirely below zero and {sum(ci.lower>0)} entirely above. Block lengths are sensitivity settings for the same paired forecasts.",
        "Pointwise intervals below zero",table(ci_negative),
        "## Volatility regimes",table(regimes[regimes.regime!="all"]),
        "The LSTM had higher RMSE and QLIKE than the flattened control in the high-volatility regime. On the retrospective extreme subset its RMSE, MAE and QLIKE exceeded all five comparators.",
        "Low, medium and high labels use lagged volatility and fold-specific outer-training terciles. The extreme subset uses subsequently realized targets and a training-target 95th percentile. Its 140 origins are retrospective and descriptive.",
        "## Seed stability and convergence",table(summary.reset_index()),table(spread),table(behavior),
        "Seed standard deviations describe initialization sensitivity. Overfit flags count inner trials whose terminal training loss fell and terminal validation RMSE rose relative to the selected epoch. A flag describes a trajectory, and the retained checkpoint precedes that deterioration.",
        "## Scope","The original test observations remain excluded. The final five development targets retain their documented reconstruction limitation. Directional and regime differences alone do not establish statistical superiority or trading performance.",
        "[Fold figure](d3_fold_figure.pdf) · [Pooled figure](d3_pooled_figure.pdf) · [Pointwise intervals](d3_bootstrap_figure.pdf) · [Audit](d3_audit.md)"]
    (OUT/"d3_results.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

"""Render D2 aggregate figures and compute the scientific report from audited tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"results/tables/deep_learning"
MODELS=[f"M{i}" for i in range(1,11)]
METRICS=["rmse","mae","qlike"]


def load(name):
    return pd.read_csv(OUT/f"d2_{name}.csv")


def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/f"d2_{name}.pdf",bbox_inches="tight")
    fig.savefig(OUT/f"d2_{name}.png",dpi=240,bbox_inches="tight")
    plt.close(fig)


def lines(table,group,name,fields=METRICS):
    fig,axes=plt.subplots(1,len(fields),figsize=(4.2*len(fields),3.8),squeeze=False)
    for ax,metric in zip(axes[0],fields,strict=True):
        for label,rows in table.groupby(group,sort=False):
            values=rows.set_index("model")[metric].reindex(MODELS)
            ax.plot(MODELS,values,marker="o",markersize=4,label=str(label))
        ax.set_ylabel(metric.replace("_"," ").upper())
        ax.grid(axis="y",alpha=.2)
        ax.tick_params(axis="x",rotation=45)
    axes[0,-1].legend(fontsize=8)
    save(fig,name)


def figures(scores):
    lines(scores,"phase","pooled")
    lines(scores,"phase","augmentation_deltas",[f"{k}_pct" for k in METRICS])
    lines(load("fold_scores").query("phase=='tuned'"),"fold","folds")
    lines(load("cross_family"),"family","model_families")
    lines(load("seed_scores").query("phase=='tuned'"),"seed","seeds")
    lines(load("regimes").query("phase=='tuned' and regime!='all'"),"regime","regime_figure")
    trials=load("trials")
    selected=load("selected").query("phase=='tuned'").copy()
    import ast
    selected["median_epoch"]=selected.epochs.map(lambda value:np.median(list(ast.literal_eval(value).values())))
    overfit=trials.groupby(["model","fold"],as_index=False).overfit.mean()
    lines(selected.merge(overfit,on=["model","fold"]),"fold","learning_behavior",["median_epoch","overfit"])
    boot=load("bootstrap")
    fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True)
    for ax,k in zip(axes,METRICS,strict=True):
        g=boot[boot.metric==k]
        for offset, (block,h) in zip([-.22,0,.22],g.groupby("block"),strict=True):
            h=h.set_index("model").reindex(MODELS[1:])
            ax.hlines(np.arange(9)+offset,h.lower,h.upper,label=f"{block} sessions")
        ax.set_yticks(range(9),MODELS[1:])
        ax.axvline(0,color="gray",linestyle="--")
        ax.set_xlabel(f"{k.upper()} difference vs M1")
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8)
    save(fig,"bootstrap_figure")


def table(df):
    cols=list(df.columns)
    rows=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for r in df.itertuples(index=False,name=None):
        rows.append("| "+" | ".join(f"{v:.6g}" if isinstance(v,float) else str(v) for v in r)+" |")
    return "\n".join(rows)


def report(scores):
    tuned=scores.query("phase=='tuned'")
    control=scores.query("phase=='controlled'")
    dm=load("dm")
    runtime=load("runtime")
    trials=load("trials")
    seeds=load("seed_summary").query("phase=='tuned'")
    dispersion=load("dispersion").query("phase=='tuned'")
    extreme=load("regimes").query("phase=='tuned' and regime=='extreme'")
    cross=load("cross_family")
    sync=[]
    for family,g in cross.groupby("family"):
        base=g[g.model=="M1"].rmse.item()
        improved_sets=", ".join(g[g.rmse<base].model) or "none"
        sync.append(f"{family} ({improved_sets})")
    improved=lambda g,k:", ".join(g[g[f"{k}_delta"]<0].model) or "none"
    mins=dm.loc[dm.p_holm.idxmin()]
    counts=trials.groupby("model").overfit.agg(["sum","size"]).reset_index()
    significant=dm[dm.p_holm<.05]
    affected_seeds=load("seed_scores").query("qlike_floor_count>0")
    extbase=extreme[extreme.model=="M1"].iloc[0]
    extreme_better={k:", ".join(extreme[extreme[k]<extbase[k]].model) or "none" for k in METRICS}
    intact=load("bootstrap")
    selected=load("selected")
    text=f"""# D2 physics-enhanced MLP results

This development-only experiment isolates feature augmentation using the D1 model family and two training policies. Tuned augmentation repeats the same search per feature set. Controlled augmentation uses each D1 fold's settings and each seed's selected epoch budget. Input dimension changes parameter count and initialization geometry. The controlled comparison therefore does not identify a causal effect at fixed parameter count.

## Matched scores

The following differences use full-precision M1 as the reference. Lower is better for all three losses.

{table(scores[['phase','model',*METRICS,'rmse_pct','mae_pct','qlike_pct','negative_count','qlike_floor_count']])}

- Tuned RMSE improved for {improved(tuned,'rmse')}. MAE improved for {improved(tuned,'mae')}. QLIKE improved for {improved(tuned,'qlike')}.
- Controlled RMSE improved for {improved(control,'rmse')}. MAE improved for {improved(control,'mae')}. QLIKE improved for {improved(control,'qlike')}.
- Absolute Hurst M3 changed tuned RMSE by {tuned[tuned.model=='M3'].rmse_pct.item():+.3f}% and controlled RMSE by {control[control.model=='M3'].rmse_pct.item():+.3f}%.
- All-feature M10 changed tuned RMSE by {tuned[tuned.model=='M10'].rmse_pct.item():+.3f}% and controlled RMSE by {control[control.model=='M10'].rmse_pct.item():+.3f}%.
- The best tuned combined feature set M8–M10 was {tuned[tuned.model.isin(['M8','M9','M10'])].sort_values('rmse').model.iloc[0]} by RMSE. The best tuned single-group augmentation M2–M7 was {tuned[tuned.model.isin(MODELS[1:7])].sort_values('rmse').model.iloc[0]}.
- Feature sets below each family’s own conventional RMSE are {', '.join(sync)}. The side-by-side 30-row table gives the exact cross-family comparisons. These findings are descriptive.
- The M4/M5 rows isolate permutation entropy augmentations and the M6/M7 rows isolate diffusion augmentations. Their differences against M1 measure the combined influence of added predictors and the specified training policy.

## Initialization and convergence

{table(seeds[['model','rmse_mean','rmse_std','rmse_range','rmse_ensemble_vs_seed_mean_pct']])}

{table(counts)}

M1 had 292 late-overfitting trials out of 320. D2 used the same definition, requiring lower terminal training loss and higher terminal validation RMSE relative to the winning epoch. Seed dispersion measures sensitivity to initialization and training randomness. It does not supply a calibrated prediction interval.

Ensemble forecasts required no flooring. The affected individual networks are below. QLIKE can become very large when a negative forecast is floored. RMSE and MAE use raw outputs.

{table(affected_seeds[['phase','model','seed','negative_count','qlike_floor_count','qlike']])}

{table(dispersion[dispersion.regime.isin(['all','extreme'])][['model','regime','n','mean_sd','p95_sd']])}

The selected-settings file gives all {len(selected)} policy, feature-set and fold records with the exact seed-specific epoch counts.

## Retrospective extreme volatility

{table(extreme[['model','n',*METRICS]])}

Among the 140 extreme origins, RMSE improved for {extreme_better['rmse']}. MAE improved for {extreme_better['mae']}. QLIKE improved for {extreme_better['qlike']}. The cutoff came from each outer training window, and classifying scoring origins uses their subsequently realized targets. The common high, medium and low regimes instead use lagged realized volatility. The separate tail table covers severe underprediction and upper absolute-error quantiles.

## Paired inference

The nine prespecified contrasts yielded {len(dm)} DM tests and {len(intact)} paired moving-block percentile intervals. There were {(dm.p_holm<.05).sum()} Holm-adjusted p-values below 0.05. The minimum raw p-value was {dm.p.min():.6g}. The smallest adjusted p-value was {mins.p_holm:.6g}. Bootstrap intervals are pointwise and conditional on fitted forecasts. HAC uses actual session positions and blocks never cross scoring-fold or session gaps. The controlled results use descriptive comparisons.

Of the Holm-significant tests, {(significant.mean_loss_difference>0).sum()} favored M1 and {(significant.mean_loss_difference<0).sum()} favored the augmentation. The number of pointwise intervals entirely below zero was {(intact.upper<0).sum()}.

## Audit and scope

Completed 2,880 inner fits, 576 candidate-fold evaluations, 36 tuned winners and 360 outer fits. Logged inner fit time summed to {trials.seconds.sum():.1f} seconds. Tuned outer fits summed to {runtime.query("phase=='tuned'").seconds.sum():.1f} seconds and controlled outer fits to {runtime.query("phase=='controlled'").seconds.sum():.1f} seconds. These are sums of fit timers. Checkpointing, evaluation and audit replays add wall time.

The archive audit independently recalculated every validation ensemble and selection rank, checked epoch inheritance and independently calculated preprocessing statistics. Reloading all 360 outer checkpoints reproduced forecasts exactly. A separate CPU process refitted all nine fold-1 tuned inner winners and tuned and controlled outer models for seed 42. The other fit records were verified from stored predictions, histories and weights. The audit did not retrain losing candidates. Independent calculations checked metric formulas, Bartlett kernels, Holm adjustment and paired resamples.

D0–D1 and previous Ridge and XGBoost artifacts retain their approved content. The approved development snapshot ended on 21 March 2023. The last five targets retain their documented provenance limit. Zero original test observations were accessed. This is exploratory and does not establish causal mechanisms or trading performance. Results should inform the LSTM phase through the frozen feature sets, matched sample and comparison budgets. Differences found here do not establish which sequence inputs will work best.

See the CSVs and figures in this directory, the frozen protocol, [the audit](d2_audit.md) and [the D2 runbook](../../../docs/d2_methodology.md).
"""
    (OUT/"d2_results.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    scores=load("pooled_scores")
    figures(scores)
    report(scores)

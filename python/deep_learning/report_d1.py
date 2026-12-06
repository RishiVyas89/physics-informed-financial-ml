"""Write aggregate D1 findings from the verified machine-readable tables."""
import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"results/tables/deep_learning"


def load(name):
    return pd.read_csv(OUT/f"d1_{name}.csv")


def table(data):
    cols=list(data.columns)
    rows=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for row in data.itertuples(index=False,name=None):
        rows.append("| "+" | ".join(f"{v:.6g}" if isinstance(v,float) else str(v) for v in row)+" |")
    return "\n".join(rows)


def main():
    pooled=load("pooled_scores").drop(columns="fold")
    delta=load("differences")
    folds=load("fold_scores")
    seed=load("seed_scores").query("fold==0").drop(columns="fold")
    summary=load("seed_summary").query("fold==0").iloc[0]
    trials=load("trials")
    run=load("runtime")
    selected=json.loads((OUT/"d1_selected_parameters.json").read_text())
    entries=[dict(fold=f,hidden=str(s["winner"]["hidden"]),candidate=s["winner"]["id"],
                  lr=s["winner"]["lr"],decay=s["winner"]["weight_decay"],dropout=s["winner"]["dropout"],
                  inner_RMSE=s["winner"]["ensemble_rmse"],epochs=", ".join(map(str,s["epochs"])))
             for f,s in selected.items()]
    dm=load("dm")
    boot=load("bootstrap")
    regime=load("regimes")
    disp=load("dispersion")
    tails=load("tails")
    answers=[]
    for name,g in delta.groupby("reference",sort=False):
        better=", ".join(g.loc[g.difference<0,"metric"].str.upper()) or "none"
        worse=", ".join(g.loc[g.difference>0,"metric"].str.upper()) or "none"
        answers.append(f"- **{name}** had lower loss on {worse}. The MLP had lower loss on {better}.")
    ensemble=pooled[pooled.model=="MLP"].iloc[0]
    seed_gains=100*(1-ensemble[["rmse","mae","qlike"]].astype(float).to_numpy() /
                    summary[["rmse_mean","mae_mean","qlike_mean"]].to_numpy())
    early=int((trials.stop_epoch<200).sum())
    chosen_trials=trials.merge(pd.DataFrame(entries).assign(fold=lambda d:d.fold.astype(int))[["fold","candidate"]],
                                left_on=["fold","id"],right_on=["fold","candidate"])
    typical_gap=[]
    for f,record in selected.items():
        sample=chosen_trials[chosen_trials.fold==int(f)]
        typical_gap.append(f"fold {f} {int((sample.stop_epoch-sample.best_epoch).median())}")
    findings="\n".join(answers)
    significant=int((dm.p_holm<.05).sum())
    direction="lower" if seed_gains[0]>0 else "higher"
    body=f"""# D1 conventional MLP results

The development run completed 320 inner fits, 64 ensemble candidate evaluations and 20 outer refits. The five-seed ensemble supplied 1,008 matched forecasts. The separate 36-test D1 family had **{significant} Holm-adjusted p-values below 0.05**. The minimum adjusted p-value was {dm.p_holm.min():.6g} and the minimum raw p-value was {dm.p.min():.6g}. These development comparisons are exploratory.

## Pooled and fold-level comparisons

{table(pooled)}

{findings}

Negative differences favor MLP. The changes below use the archived full-precision comparators.

{table(delta)}

{table(folds)}

## Selection and convergence

Epoch counts follow seeds 42, 123, 2026, 31415 and 27182. The chosen configuration varies by fold under the frozen selection rule.

{table(pd.DataFrame(entries))}

{early} of 320 fits stopped before the 200-epoch cap. Median epochs between the best and last checkpoints for selected configurations were {', '.join(typical_gap)}. In {int(trials.train_improved_validation_worsened_after_best.sum())} fits, training loss fell and validation RMSE rose between the selected and terminal checkpoints. This is evidence of within-fold overfitting late in training. Outer errors also reflect regime change and finite-sample variation.

The plotted learning curves use seed 42 of the inner validation winner in each fold. This rule uses the fixed first seed and the inner-selected candidate regardless of outer score.

## Initialization sensitivity

{table(seed)}

{table(pd.DataFrame([summary.drop(labels="fold")]))}

Ensemble RMSE was {abs(seed_gains[0]):.2f}% {direction} than the mean individual RMSE. The ensemble changes relative to typical individual MAE and QLIKE were {-seed_gains[1]:+.2f}% and {-seed_gains[2]:+.2f}%. Materiality can be judged against the observed seed range and the comparator differences. Ensemble variation under repeated draws of five new seeds was outside this design. Seed-level SD measures training randomness conditional on these folds.

{table(disp)}

## Paired inference

All 36 statistics and raw/adjusted p-values appear in [DM results](d1_dm.csv). The main statistic for RMSE uses squared-error loss. The bootstrap intervals below use actual trading-session adjacency, contiguous runs within fold, and 5,000 paired resamples. The intervals are pointwise and conditional on fitted forecasts. At length 60, the 52-session run contributes its fixed observed weight in every replicate.

{table(boot)}

## Regimes and tail behavior

Training-window RV22 terciles define forecast-time regimes. The extreme subset uses outer-training target quantiles and retrospective scoring targets. All models share the same memberships.

{table(regime[regime.regime!="all"])}

{table(tails[tails.regime.isin(["all","extreme"])])}

## Runtime and audit scope

The inner searches took {run.groupby('fold').tuning_seconds.first().sum():.2f} seconds in total, including search bookkeeping and validation. Outer fits took {run.seconds.sum():.2f} seconds in total. Inner and outer training used {int(trials.steps.sum()):,} and {int(run.steps.sum()):,} optimizer steps across {int(trials.stop_epoch.sum()):,} and {int(run.stop_epoch.sum()):,} epochs. The median recorded outer inference call was {run.inference_ms.median():.3f} ms for a prepared 252-row float32 tensor, including original-unit conversion. These single-call timings exclude disk I/O and feature scaling. The 20 model files occupy {int(run.bytes.sum()):,} bytes. The run used CPU with two intra-op and one inter-op thread. The original D1 host recorded 2.41 GiB available before training.

The run used the D0 protocol, including the original complete-case sample and five-session gaps. The final five targets retain the upstream provenance limitation explained in D0. Private archives contain the dated forecasts, validation predictions, loss trajectories and fitted objects. Aggregate figures and tables share this directory. D1 provides the conventional control for D2 because its predictor set, search budget, seed ensemble and evaluation protocol are fixed. Its measured performance sets the comparison baseline.

See [audit](d1_audit.md), [reproducibility manifest](d1_reproducibility.json) and [methodology](../../../docs/deep_learning_methodology.md).
"""
    (OUT/"d1_results.md").write_text(body,encoding="utf-8")


if __name__=="__main__":
    main()

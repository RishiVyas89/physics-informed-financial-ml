"""Complete the bounded audit and render the D4-B aggregate research reports."""
import hashlib
import json
import subprocess
import sqlite3
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_d3 import table
from run_d4 import APPROVED,HERE,OUT,PRIVATE,ROOT,digest
from run_d4_extended import extended_settings as settings


def read(name):
    return pd.read_csv(OUT/f"d4_{name}.csv")


def figures(scores,ci):
    pooled=scores[(scores.fold==0)&(scores.group!="L1")]
    fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout="constrained")
    for ax,k in zip(axes,["rmse","mae","qlike"],strict=True):
        for phase,offset,color in [("tuned",-.18,"#174a62"),("controlled",.18,"#b46b3d")]:
            g=pooled[pooled.phase==phase]
            ax.bar(np.arange(4)+offset,g[k+"_pct"],.35,color=color,label=phase)
        ax.axhline(0,color="black",lw=.7)
        ax.set(xticks=range(4),xticklabels=["Hurst","Entropy","Diffusion","All"],ylabel=k.upper()+" change (%)")
    axes[-1].legend(fontsize=8)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"d4_augmentation.{ext}",dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout="constrained")
    for ax,k in zip(axes,["rmse","mae","qlike"],strict=True):
        for (length,part),dy,col in zip(ci[ci.metric==k].groupby("block"),[-.2,0,.2],["#174a62","#9b5829","#52816b"],strict=True):
            ax.hlines(np.arange(4)+dy,part.lower,part.upper,label=str(length),lw=2,color=col)
        ax.set_yticks(range(4),["Hurst","Entropy","Diffusion","All"])
        ax.axvline(0,color="black",lw=.7)
        ax.set_xlabel(k.upper()+" difference")
    axes[-1].legend(title="Block (sessions)",fontsize=8)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"d4_bootstrap_figure.{ext}",dpi=220)
    plt.close(fig)


def main():
    p,sig,deadline=settings()
    assert time.time()<deadline
    selected,scores,dm,ci,regimes,spread,trials,cross,tails=map(read,
        ["selected","scores","dm","bootstrap","regimes","dispersion","trials","cross_family","tails"])
    winners=selected.set_index(["fold","group","phase"])
    expected=set()
    for f,g,s,i in p["audit_slots"]:
        w=int(winners.loc[(f,g,"tuned"),"id"])
        b=int(winners.loc[(f,"L1","tuned"),"id"])
        for group,phase,c in [(g,"inner",i),(g,"inner",w),(g,"tuned",w),(g,"controlled",b),("L1","inner",b),("L1","tuned",b)]:
            expected.add(f"{f}/{group}/{phase}/{c}/{s}")
    clean=PRIVATE/"clean-checkout"/PRIVATE.relative_to(ROOT)
    runs=[json.loads(x.read_text()) for x in (PRIVATE/"train_summary.json",PRIVATE/"audit_summary.json",clean/"clean_summary.json")]
    keys=[k for r in runs for k in r["replayed"]]
    assert len(keys)==len(expected) and set(keys)==expected and 25<=len(keys)<=30
    assert digest(clean/"maps.npz")==digest(PRIVATE/"maps.npz")
    assert len(trials)==1780 and len(read("rankings"))==320 and sum(trials.phase!="inner")==180
    historic=json.loads((OUT/"original_environment.json").read_text())
    assert all(digest(ROOT/k)==v for k,v in historic["sha256"].items())
    for r in pd.read_csv(OUT/"private/d3/final_integration_inventory.csv").itertuples():
        assert digest(ROOT/r.path)==r.sha256
    assert historic["pip_freeze"]==subprocess.check_output([str(ROOT/".venv/Scripts/python.exe"),"-m","pip","freeze","--all"],text=True).splitlines()
    figures(scores,ci)
    pooled=scores[scores.fold==0].drop(columns="fold")
    sigtests=dm[dm.p_holm<.05]
    diag=trials[trials.phase=="inner"].groupby("group").agg(inner_fits=("id","size"),median_best=("best_epoch","median"),
                      median_stop=("stop_epoch","median"),late_flags=("late_overfit","sum")).reset_index()
    sections=["# D4-B matched LSTM physics ablations",
        "Each forecast uses the same 1,008 development scoring origins. L1 was retuned after 19 training origins were excluded per training partition. The four augmentations use complete Hurst (L2), entropy (L3), diffusion (L4) or combined physics (L5) features.",
        "## Effect of rematching the conventional reference",table(read("baseline_comparison")),
        "Both the training population and the resulting validation selection can change in this comparison. Neither baseline uses physics features.",
        "## Pooled forecasting results",table(pooled),
        "Percentage differences use the new matched L1 denominator. Negative values favor augmentation. Tuned rows are primary. Controlled rows inherit L1 hyperparameters and epochs, but the input width changes parameter count and initialization geometry.",
        "## Fold scores",table(scores[scores.fold>0]),"## Selected configurations and epochs",table(selected),
        "Epoch lists follow seeds 42, 123, 2026, 31415 and 27182.",
        "## Inference",f"{len(sigtests)} of 48 DM tests passed one global Holm correction at 5%. The smallest raw p-value was {dm.p.min():.6g}; the smallest adjusted p-value was {dm.p_holm.min():.6g}. Loss differences are tuned augmentation minus matched L1.",
        table(sigtests) if len(sigtests) else "No adjusted test crossed the threshold.",
        f"Of 36 pointwise 95% paired bootstrap intervals, {sum(ci.upper<0)} lie below zero and {sum(ci.lower>0)} above zero. Each interval is conditional on the fitted forecasts. Repeated block lengths are sensitivity analyses.",
        "[All 48 DM tests](d4_dm.csv) · [All 36 intervals](d4_bootstrap.csv)",
        "## Volatility regimes and tails",table(regimes[regimes.regime=="extreme"]),
        "Regime terciles use lagged volatility on the matched outer training population. Extreme membership uses subsequently realized five-session targets and fold-specific training 95th percentiles. It is retrospective and descriptive.",
        table(tails[tails.regime=="all"]), "Positive underprediction errors equal realized minus forecast volatility. [All regimes](d4_regimes.csv) · [Tail quantiles](d4_tails.csv)",
        "## Seed sensitivity and convergence",table(spread[spread.regime=="all"]), table(diag),
        "The late flag compares terminal training MSE and validation RMSE with the selected epoch. Lower training MSE and higher validation RMSE flag deterioration after the retained checkpoint. [Seed-specific scores](d4_seeds.csv) · [All trial statistics](d4_trials.csv) · [Selected inner curves for seed 42](d4_winner_curves.csv)",
        "## Cross-family comparison",table(cross),
        "Percentage changes use each family's own conventional reference. Forecast dates, fold assignments and actual targets align. Historical Ridge, XGBoost and MLP used the original larger training partitions; their differences from D4 also reflect model capacity, selection and optimization. These repeated development analyses support no causal or physical mechanism claims. The terminal five development targets retain their documented reconstruction limitation.",
        "[Audit](d4_audit.md) · [Reproducibility](d4_reproducibility.json)"]
    (OUT/"d4_results.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")
    timing=trials.groupby("phase").seconds.sum().to_dict()
    started=json.loads((OUT/"d4_approval.json").read_text(encoding="utf-8-sig"))["started_utc"]
    elapsed=(time.time()-started)/60
    first_path=PRIVATE/"first_process.json"
    first=json.loads(first_path.read_text(encoding="utf-8-sig")) if first_path.exists() else {}
    segmented=(PRIVATE/"resume_receipt.json").exists()
    original_lo=runs[0]["wall_seconds"]+(first["wall_seconds_lower"] if segmented else 0)
    original_hi=runs[0]["wall_seconds"]+(first["wall_seconds_upper"] if segmented else 0)
    receipt=json.loads((PRIVATE/"resume_receipt.json").read_text()) if segmented else {"checksums":{}}
    with sqlite3.connect((PRIVATE/"fits.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db:
        archived=dict(db.execute("SELECT key,sha FROM records"))
    assert all(archived[k]==v for k,v in receipt["checksums"].items())
    original_wall=[original_lo,original_hi]
    peak=max(r["peak_MiB"] for r in runs)
    (OUT/"d4_audit.md").write_text(f"""# D4-B targeted research audit

The approved protocol retained SHA-256 {APPROVED}. All 1,780 original records were checksummed and independently checked for stopping decisions, step counts and key identity. All 320 candidate-fold ensemble scores and rankings were recalculated. All 180 final model weights and training scalers were reloaded to reproduce saved forecasts. Controlled keys and epochs matched the newly fitted L1 winners. All groups used identical common origin maps; unique-session predictor means and standard deviations were cross-checked against direct calculations.

Exactly {len(keys)} representative fresh fits matched the prespecified keys. Histories, selected epochs, weights, scalers and forecasts matched exactly. The first slot used a separate local parent checkout and the independently provisioned locked CPU environment from the D3 offline audit. The clean checkout regenerated the common maps and passed D4 synthetic tests in fresh interpreters. Deterministic same-code replay supplements the independent calculations of ranking, loss formulas, dense Bartlett kernels, Holm and direct paired block resampling.

Original training elapsed time across runner segments was between {original_lo:.2f} and {original_hi:.2f} seconds, including host standby. The first worker exit time was bounded by its observed timeout and the subsequent receipt. All {len(receipt["checksums"])} pre-resume records retained their original payload digests. See the [runtime diagnostic](d4_runtime_diagnostic.md) for the independent process sample. Main and clean replay runners took {runs[1]['wall_seconds']:.2f} and {runs[2]['wall_seconds']:.2f} seconds. From approval recording to this audit, elapsed time was {elapsed:.2f} minutes of the 2,160-minute extended overall allowance. Maximum observed runner working set was {peak:.1f} MiB. It measures a single process. Timing varies with machine load.

Both package inventories, 52 historical artifact hashes, all 39 D3 approval entries, the development data hash and the frozen reference hashes matched. Dated forecasts, maps, protected SQLite records, fitted states and the clean audit checkout remain private. The original test observations were excluded. No D5 work was performed.
""",encoding="utf-8")
    public=[f for f in sorted(OUT.glob("d4_*")) if f.is_file() and f.name!="d4_reproducibility.json" and not f.name.startswith("d4_checkpoint_")]
    result=dict(parent=p["parent"],protocol=APPROVED,signature=json.loads(sig),original=1780,refits=len(keys),
        expected_keys=sorted(expected),runs=runs,fit_seconds=timing,first_process=first,original_runner_seconds=original_wall,peak_runner_MiB=peak,elapsed_minutes=elapsed,
        private_forecast_sha256=digest(PRIVATE/"forecasts.csv"),aggregate_sha256={f.name:digest(f) for f in public},
        order=["verify_d4_design.py","run_d4.py train until eight-hour checkpoint","run_d4_extended.py train","run_d4_extended.py audit","evaluate_d4.py",
               "isolated verify_d4_design.py and test_d4.py; run_d4_extended.py clean","report_d4.py"])
    (OUT/"d4_reproducibility.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Audit verified {len(keys)} targeted refits; elapsed {elapsed:.2f} min, peak {peak:.1f} MiB")


if __name__=="__main__":
    main()

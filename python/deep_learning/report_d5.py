"""Render development-only D5 reports from audited aggregates and receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from report_d3 import table
from run_d5 import OUT,PRIVATE,ROOT,P,APP


def read(name):
    return pd.read_csv(OUT/f'd5_{name}.csv')


def figure(scores,coef,contrib,correction,ranks,reg,ci,trials,seeds):
    fig,axes=plt.subplots(3,3,figsize=(14,11),layout='constrained')
    ax=axes.ravel()
    for i,k in enumerate(['rmse','mae','qlike']):
        scores[scores.fold>0].pivot(index='fold',columns='group',values=k).plot(ax=ax[i],marker='o',legend=i==0)
        ax[i].set_ylabel(k.upper())
    coef[coef.partition=='outer'].set_index('fold')[['daily_weight','weekly_weight','monthly_weight']].plot.bar(ax=ax[3])
    ax[3].set_ylabel('Dimensionless NNLS weight')
    contrib[contrib.regime=='all'].pivot(index='fold',columns='component',values='mean_origin_share').plot.bar(stacked=True,ax=ax[4])
    ax[4].set_ylabel('Mean share of baseline variance')
    correction[correction.regime=='all'].pivot(index='fold',columns='group',values='mean_abs_g').plot.bar(ax=ax[5])
    ax[5].set_ylabel('Mean absolute log correction')
    for (g,f),v in ranks[ranks.group.isin(['P4','P5'])].groupby(['group','fold']):
        v=v.sort_values('strength')
        ax[6].semilogx(v.strength,v.rmse,marker='o',label=f'{g} fold {f}')
    ax[6].set(xlabel='Penalty strength',ylabel='Inner ensemble RMSE')
    ax[6].legend(fontsize=7,ncol=2)
    reg.pivot(index='regime',columns='group',values='rmse').plot.bar(ax=ax[7],legend=False)
    ax[7].set_ylabel('RMSE by regime')
    reg[reg.regime=='extreme'].set_index('group').severe_under.plot.bar(ax=ax[8])
    ax[8].set_ylabel('Severe extreme underpredictions')
    fig.savefig(OUT/'d5_diagnostics.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,(metric,v) in zip(axes[0],ci.groupby('metric'),strict=True):
        for j,(b,q) in enumerate(v.groupby('block')):
            ax.hlines(np.arange(4)+j*.18,q.lower,q.upper,label=str(b),color=f'C{j}')
        ax.set_yticks(np.arange(4)+.18,q.group);ax.axvline(0,color='gray');ax.set_xlabel('P4 minus comparator '+metric)
        ax.legend(title='Block')
    c=correction[correction.regime=='all'].copy()
    c['near_bound']=c.near_lower+c.near_upper
    c.pivot(index='fold',columns='group',values='near_bound').plot.bar(ax=axes[1,0],ylabel='Fraction near either bound')
    trials[trials.phase=='inner'].boxplot(column='best_epoch',by='group',ax=axes[1,1])
    axes[1,1].set(title='Selected inner epochs',ylabel='Epoch')
    seeds[seeds.fold==0].boxplot(column='rmse',by='group',ax=axes[1,2])
    axes[1,2].set(title='Pooled seed RMSE',ylabel='RMSE')
    fig.suptitle('')
    fig.savefig(OUT/'d5_uncertainty.png',dpi=150)
    plt.close(fig)


def main():
    scores,coef,contrib,c,ranks,reg,dm,ci,trials,seeds,refs=map(read,['scores','coefficients','contributions',
        'corrections','rankings','regimes','dm','bootstrap','trials','seeds','references'])
    clean=PRIVATE/'clean-checkout'/PRIVATE.relative_to(ROOT)
    runs=[json.loads((folder/f'{mode}_summary.json').read_bytes()) for mode,folder in
          [('train',PRIVATE),('audit',PRIVATE),('clean',clean)]]
    winners=ranks[ranks['rank']==1]
    expected=[]
    for f,g,seed in P['audit']['slots']:
        i=int(winners.query('fold==@f and group==@g').iloc[0].id)
        expected.extend([f'{f}/{g}/inner/{i}/{seed}',f'{f}/{g}/outer/{i}/{seed}'])
        if g in ('P4','P5'):
            far=max(range(1,4),key=lambda n:(abs(n-i),-n));expected.append(f'{f}/{g}/inner/{far}/{seed}')
    keys=[k for run in runs for k in run['refits']]
    assert len(keys)==13 and set(keys)==set(expected) and set(runs[2]['refits'])==set(expected[:2])
    assert len(trials)==240 and len(coef)==8 and len(winners)==16 and len(ranks)==32
    figure(scores,coef,contrib,c,ranks,reg,ci,trials,seeds)
    pooled=scores[scores.fold==0].set_index('group')
    pct=100*(pooled.loc['P4',['rmse','mae','qlike']]/pooled[['rmse','mae','qlike']]-1)
    sig=dm[dm.p_holm<.05]
    bootstrap=ci.assign(favors_P4=ci.upper<0,favors_reference=ci.lower>0).groupby('group')[['favors_P4','favors_reference']].sum().reset_index()
    inner=trials[trials.phase=='inner']
    diag=inner.groupby('group').agg(median_best=('best_epoch','median'),median_terminal=('stop_epoch','median'),
        late_flags=('late_overfit','sum'),fits=('seed','size')).reset_index()
    runtime=pd.DataFrame([dict(mode=m,elapsed_seconds=r['end']-r['start'],process_cpu_seconds=r['cpu'],peak_MiB=r['peak_MiB'])
                          for m,r in zip(['train','audit','clean'],runs,strict=True)])
    sections=['# D5-B physics-guided development forecasts',
        'All rows use the original 1,008 matched scoring origins in four folds. Negative P4-minus-comparator differences favor P4. P0 is the archived MLP, P1 the positive MLP, P2 the structural baseline, P3 the free hybrid, P4 the regularized hybrid and P5 the generically regularized positive MLP.',
        '## Pooled scores',table(pooled.reset_index().drop(columns='fold')),
        'P4 percentage changes relative to each group',table(pct.reset_index()),
        '## Fold scores',table(scores[scores.fold>0]),'## Historical descriptive comparisons',table(refs),
        'D4 rematched LSTM training partitions had 19 fewer origins. P0 used a different search. Differences against these archives cannot isolate positivity or architecture effects.',
        '## Selected configurations',table(winners[['fold','group','strength','epochs','rmse']]),
        'Epoch order follows seeds 42, 123, 2026, 31415 and 27182. All 32 candidate-fold validation scores, including losing strengths, are in [rankings](d5_rankings.csv).',
        '## Inference',f'{len(sig)} of 48 primary DM tests passed one Holm adjustment. Smallest adjusted p = {dm.p_holm.min():.6g}.',
        table(sig) if len(sig) else 'No adjusted rejection. Statistical equivalence was not tested.',
        'Counts of pointwise 95% paired bootstrap intervals excluding zero, conditional on fitted forecasts:',table(bootstrap),
        '[All DM tests](d5_dm.csv) · [All intervals](d5_bootstrap.csv)',
        '## Structural decomposition',table(coef),'The intercept is daily squared-return variance. Multiply it by five for its horizon contribution. The other coefficients multiply the daily, five-session or 22-session daily-scale proxy, respectively, before multiplication by five. The contributions below are additive in variance space. The square root yields the P2 forecast.',
        table(contrib[contrib.regime=='all']),'[All regime-specific contributions](d5_contributions.csv)',
        '## Corrections',table(c[c.regime=='all']),'Near-bound fractions use abs(g) ≥ 0.95 log(2) on individual seed forecasts. Positive is the proportion above zero. Multiplier quantiles apply to exp(g). [Regime breakdown](d5_corrections.csv)',
        '## Regimes, tails and seed stability',table(reg[reg.regime.isin(['all','extreme'])]),
        'Outer training RV22_past terciles define causal volatility regimes. The retrospective extreme subset exceeds or equals the outer training target 95th percentile. Severe underprediction means forecast below half the realization. Seed SD is the mean within-origin sample SD. [Full regime table](d5_regimes.csv) · [Seed and fold scores](d5_seeds.csv)',
        '## Convergence',table(diag),'Late flags require lower final training MSE and higher final validation RMSE than at the retained checkpoint. [All fits](d5_trials.csv)',
        '## Limits of interpretation','Nonnegative output ensures positivity. Ordinary weight regularization penalizes parameters; structural regularization penalizes the log correction relative to P2. Equal nominal strengths have different scales. P2 minimizes a variance-space objective. A learned correction can compensate for the square-root expectation mismatch as well as nonlinear relationships. The factor-of-two bound is prespecified. Overlapping components and repeated development analysis do not identify causal physical processes or establish architectural novelty. The final five development labels retain their reconstruction limitation.',
        '## Audit',table(runtime),f'Original fit-loop timers totaled {trials.seconds.sum():.2f} elapsed seconds and {trials.cpu.sum():.2f} process CPU seconds. Runner elapsed includes setup and verification; CPU can exceed elapsed with two threads.',
        'All eight structural solutions passed independent active-face least-squares and KKT checks. All 240 checksummed records, 32 ensemble rankings, stopping decisions and 80 final model reloads were verified. Training and scoring components recombined to squared baseline forecasts. Separate chronological inputs determine training scaling and immutable coefficients. The 13 prespecified fresh refits matched states, histories, corrections and forecasts, including two in a separate parent checkout using the independently provisioned D3 locked CPU environment. These deterministic replays complement independent metric formulas, dense Bartlett kernels, Holm recalculation and direct paired segmented resampling.',
        '[Diagnostic figures](d5_diagnostics.png) · [Inference and convergence figures](d5_uncertainty.png)']
    (OUT/'d5_results.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    (OUT/'d5_audit.json').write_text(json.dumps(dict(parent=P['parent'],protocol=APP['protocol'],original=240,
        baselines=8,rankings=32,outer_reloads=80,runs=runs,audit_keys=expected),indent=2)+'\n')


if __name__=='__main__':
    main()

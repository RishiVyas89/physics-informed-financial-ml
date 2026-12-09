"""Publish D6-C descriptive comparisons and deterministic vector figures."""
import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from review_d6c import model_id
from robustness_d6c import AREA, ATTR, CON, METRICS, ROOT, SPEC, read, write_tables

FIG = ROOT/'results/figures/robustness'
PANEL = SPEC['panel']
LABELS = [s.replace('Ridge/E0 Conventional','Ridge conventional')
          .replace('Ridge/E3 Absolute Physics','Ridge absolute Hurst + PE')
          .replace('Ridge/E5 All Physics','Ridge all physics') for s in PANEL]
COLORS = plt.get_cmap('tab20')(np.linspace(0, 1, len(PANEL)))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})


def supplement(out):
    load = lambda name: read(out/(name+'.csv'))
    registry = read(CON/'model_registry.csv').query("score_population=='development-1008'")
    workload = read(CON/'computational_workload.csv')
    bias = load('bias')[['model',*METRICS]]
    fold = load('fold_stability')
    context = load('mapping')
    selection = read(ATTR/'stability.csv')
    rank = selection.groupby(['model','unit','dimension','reference'],dropna=False).rho.median().reset_index()
    rank['canonical_model'] = rank.model.map(model_id)
    rank['method'] = np.where(rank.model.str.startswith('XGB/'), 'TreeSHAP', 'Integrated Gradients')
    rank = rank.merge(fold, left_on='canonical_model',right_on='model',suffixes=('','_forecast')).drop(columns='model_forecast')
    share = read(ATTR/'group.csv').query("grouping=='physics total' and group=='all physics' and unit=='forecast'")
    share = share[(share.member.eq('ensemble') & share.reference.eq('mean')) |
                  (share.member.eq('tree') & share.reference.eq('native'))]
    mapping = share.merge(context[['model','canonical_model','baseline']],on='model',validate='many_to_one')
    for col in METRICS:
        score = load('folds').set_index(['model','fold'])[col]
        mapping[col+'_pct'] = [100*(score.loc[(m,f)]/score.loc[(b,f)]-1)
                               for m,b,f in zip(mapping.canonical_model,mapping.baseline,mapping.fold,strict=True)]
    mapping['method'] = np.where(mapping.member.eq('tree'),'TreeSHAP','Integrated Gradients')

    complexity = bias.merge(registry[['model_id','phase','family','policy','parameters','architecture']],
                            left_on='model',right_on='model_id',validate='one_to_one').drop(columns='model_id')
    def counts(parameter):
        string = str(parameter)
        if string.startswith('['):
            return ast.literal_eval(string)
        if string.isdigit():
            return [int(string)]
        if 'neural + ' in string:
            return [sum(int(c) for c in string.split() if c.isdigit())]
        return []
    p = complexity.parameters.map(counts)
    complexity['parameters_min'] = p.map(lambda values:min(values,default=np.nan))
    complexity['parameters_max'] = p.map(lambda values:max(values,default=np.nan))
    complexity['parameters_median'] = p.map(lambda values:np.median(values) if values else np.nan)
    write_tables(out,dict(attribution_stability=rank, attribution_fold_context=mapping, complexity=complexity,
                          workload=workload))


def plot(out, figdir):
    figdir.mkdir(parents=True,exist_ok=True)
    def load(n): return read(out/(n+'.csv'))
    def save(fig,name):
        fig.savefig(figdir/(name+'.pdf'), bbox_inches='tight', metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    def panel_matrix(frame,col,index):
        return frame.pivot(index='model',columns=index,values=col).reindex(PANEL)
    def heat(ax,q,title,palette='viridis',norm=None):
        im=ax.imshow(q.to_numpy(),aspect='auto',cmap=palette,norm=norm)
        ax.set_xticks(range(len(q.columns)),q.columns)
        ax.set_yticks(range(len(PANEL)),LABELS if ax.get_subplotspec().is_first_col() else [])
        ax.set_title(title)
        ax.figure.colorbar(im,ax=ax,shrink=.65)
    fig,axes=plt.subplots(1,3,figsize=(11,5),layout='constrained')
    fold=load('folds').query('fold>0')
    for ax,k in zip(axes,METRICS):
        heat(ax,panel_matrix(fold,k,'fold'),k.upper())
        ax.set_xlabel('Chronological fold')
    save(fig,'fold_stability')

    regime=load('regimes')
    fig,axes=plt.subplots(1,3,figsize=(12,5),layout='constrained')
    for ax,k in zip(axes,METRICS):
        q=panel_matrix(regime,k,'regime').reindex(columns=['low','medium','high','retrospective_extreme'])
        q.columns=['Low','Medium','High','Extreme']
        heat(ax,q,k.upper(),norm=LogNorm() if k=='qlike' else None)
        ax.tick_params(axis='x',rotation=30)
    save(fig,'regime_and_extreme')

    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    bias=load('bias').set_index('model').loc[PANEL]
    axes[0].barh(LABELS,bias.mean_error,color=COLORS)
    axes[0].invert_yaxis()
    axes[0].axvline(0,color='.25',lw=.8)
    axes[0].set_xlabel('Mean forecast minus target · volatility')
    cal=load('calibration')
    for label,m,c in zip(LABELS,PANEL,COLORS,strict=True):
        z=cal[cal.model==m]
        axes[1].plot(z.mean_forecast,z.mean_target,marker='.',lw=1,color=c,label=label)
    hi=max(axes[1].get_xlim()[1],axes[1].get_ylim()[1])
    axes[1].plot([0,hi],[0,hi],color='.5',ls=':',lw=1)
    axes[1].set(xlabel='Mean forecast · volatility',ylabel='Mean realization · volatility')
    axes[1].legend(loc='upper left',fontsize=6,ncol=2)
    save(fig,'bias_and_calibration')

    trade=load('tradeoffs').query("dimension=='population'").copy()
    trade=trade[trade.model.isin(PANEL)]
    trade['pair']=trade.model+' vs '+trade.baseline
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True,layout='constrained')
    for ax,col in zip(axes,['se','qlike']):
        values=trade[col+'_delta_per_all_origins']
        ax.barh(trade.pair,values,color=np.where(values<0,'#168678','#ac523f'))
        ax.axvline(0,color='.3',lw=.8)
        ax.set_xlabel('Δ mean squared error · volatility²' if col=='se' else 'Δ mean variance QLIKE')
    axes[0].invert_yaxis()
    save(fig,'loss_tradeoffs')

    fig,axes=plt.subplots(1,3,figsize=(11,5),layout='constrained')
    conc=load('error_concentration')
    extra='D4/controlled/L5'
    highlights={'Ridge/E0 Conventional':'#426695','D4/tuned/L1':'#168678','D2/tuned/M10':'#ac523f',extra:'black'}
    for ax,kind,title in zip(axes,['ae','se','qlike'],['Absolute error','Squared error','Variance QLIKE']):
        order = [m for m in PANEL if m not in highlights] + list(highlights)
        for name in order:
            z=conc[(conc.loss==kind)&(conc.model==name)]
            ax.plot(z.worst_pct,100*z.loss_fraction,marker='.',color=highlights.get(name,'.8'),
                    ls='--' if name==extra else '-',label=name if name in highlights else '_other')
        ax.set(xlabel='Worst origins (%)',title=title,xticks=[1,5,10],ylim=(0,103))
    axes[0].set_ylabel('Share of total loss (%)')
    axes[0].legend(fontsize=7)
    save(fig,'error_concentration')

    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    a=load('mapping')
    for ax,phase,method in zip(axes,['XGB','neural'],['TreeSHAP','Integrated Gradients']):
        for r in a.itertuples():
            if r.model.startswith('XGB') != (phase=='XGB'):
                continue
            x=100*r.mean_fold_physics_fraction
            highlight = phase!='XGB' or r.model in ('XGB/X3','XGB/X10')
            ax.scatter(x,r.rmse_pct,color='#426695' if highlight else '.65')
            if highlight:
                ax.annotate(r.model,(x,r.rmse_pct),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.axhline(0,color='.4',lw=.8)
        ax.set(xlabel='Physics share (%)',title=method,xlim=(10,56) if phase=='XGB' else (20,85))
    for ax in axes:
        ax.set_ylabel('Matched pooled RMSE change (%)')
    save(fig,'attribution_and_forecasting')

    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    c=load('complexity')
    for family,z in c[c.parameters_median.notna()].groupby('family'):
        axes[0].scatter(z.parameters_median,z.rmse,label=family,alpha=.75)
    axes[0].set(xscale='log',xlabel='Median fold parameter count',ylabel='Pooled RMSE · volatility')
    axes[0].legend(fontsize=7)
    w=load('workload').query("phase in ['D1','D2','D3','D4','D5']")
    axes[1].bar(w.phase,w.inner_training,label='Inner search',color='#466c97')
    axes[1].bar(w.phase,w.final_models,bottom=w.inner_training,label='Final fits',color='#dcac58')
    axes[1].set_ylabel('Original financial fits across phase')
    axes[1].legend(fontsize=8)
    save(fig,'complexity_and_workload')

    fig,ax=plt.subplots(figsize=(6,3.2),layout='constrained')
    q=load('floor_failure')
    ax.bar(['Pooled','Retrospective extreme','Descriptive · omit floor hit'],q.qlike,
           color=['#ac523f','#466c97','#888888'])
    ax.set(yscale='log',ylabel='Mean variance QLIKE · log scale')
    ax.tick_params(axis='x',rotation=12)
    for i,v in enumerate(q.qlike):
        ax.annotate(f'{v:,.3g}',(i,v),xytext=(0,3),textcoords='offset points',ha='center')
    save(fig,'d4_floor_failure')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=AREA)
    parser.add_argument('--figures',type=Path,default=FIG)
    args=parser.parse_args()
    supplement(args.output)
    plot(args.output,args.figures)


if __name__=='__main__':
    main()

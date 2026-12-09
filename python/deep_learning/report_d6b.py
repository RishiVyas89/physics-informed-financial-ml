"""Aggregate verified explanation checkpoints without exporting scoring rows."""
from itertools import combinations
import json
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explain_d6b import P,SEEDS,PRIVATE,OUT,T,ROOT,category,digest

FIG=ROOT/'results/figures/attribution'


def subgroup(n):
    family=category(n)
    if family=='conventional':return family
    if family=='diffusion':return family+(' centered' if 'centered' in n else ' raw')
    return family+(' absolute' if 'abs' in n else ' signed')


def aggregate():
    features=[];groups=[];temporal=[];verification=[];perm=[];struct=[];logs=[];times=[];artifacts=[]
    for label,cols in P['features'].items():
        for fold in P['folds']:
            path=PRIVATE/(label.replace('/','_')+f'_fold{fold}.pkl')
            assert digest(path)==path.with_suffix('.sha256').read_text()
            o=pickle.loads(path.read_bytes());assert (o['label'],o['fold'])==(label,fold)
            ident=dict(model=label,fold=fold)
            times.append(dict(**ident,**{k:o[k] for k in ['seconds','cpu','peak_MiB']}))
            for j,sha in enumerate(o['hashes']):artifacts.append(dict(**ident,component=j+1,sha256=sha))
            verification.extend(dict(**ident,**r) for r in o.get('checks',[]))
            perm.extend(dict(**ident,**r) for r in o.get('perm',[]))
            s=o.get('struct',{})
            if label=='D5/P2':
                mat=s['components']
                for i,n in enumerate(['intercept','daily','weekly','monthly']):
                    struct.append(dict(**ident,component=n,mean_variance=mat[:,i].mean(),mean_share=(mat[:,i]/mat.sum(axis=1)).mean()))
            for seed in SEEDS:
                if seed in s:
                    raw,g=s[seed];mult=np.exp(g)
                    logs.append(dict(**ident,seed=seed,mean_raw=raw.mean(),mean_g=g.mean(),mean_abs_g=abs(g).mean(),positive=(g>0).mean(),
                        multiplier_p05=np.quantile(mult,.05),multiplier_median=np.median(mult),multiplier_p95=np.quantile(mult,.95),
                        near_lower=(g<=-.95*np.log(2)).mean(),near_upper=(g>=.95*np.log(2)).mean(),
                        mean_baseline=s['baseline'].mean(),mean_forecast=np.mean(s['baseline']*mult)))
            attrs=o.get('attrs',{})
            for unit,ref in set((u,r) for _,u,r in attrs):
                members=[a for (seed,u,r),a in attrs.items() if (u,r)==(unit,ref)]
                if len(members)==5:attrs['ensemble',unit,ref]=np.mean(members,axis=0)
            for (seed,unit,ref),a in attrs.items():
                k=dict(**ident,member=str(seed),unit=unit,reference=ref)
                if a.ndim==2:a=a[:,None,:]
                mass=abs(a).mean(axis=0)
                for i,n in enumerate(cols):
                    features.append(dict(**k,feature=n,family=category(n),mean_signed=a[:,:,i].sum(axis=1).mean(),
                        mean_abs=mass[:,i].sum(),abs_net_mean=abs(a[:,:,i].sum(axis=1)).mean()))
                    if a.shape[1]>1:
                        for lag,x in enumerate(mass[::-1,i]):temporal.append(dict(**k,length=a.shape[1],lag=lag,feature=n,mean_abs=x))
                defs=[('family',category),('descriptor',subgroup),('physics total',lambda n:'all physics' if category(n)!='conventional' else 'conventional')]
                for level,groupfn in defs:
                    names=np.array([groupfn(n) for n in cols])
                    for name in sorted(set(names)):
                        v=a[:,:,names==name];net=v.sum(axis=(1,2))
                        groups.append(dict(**k,grouping=level,group=name,sum_abs=np.abs(v).sum(axis=(1,2)).mean(),
                            mean_abs_net=np.abs(net).mean(),mean_signed_net=net.mean(),mass_fraction=np.abs(v).sum()/max(np.abs(a).sum(),1e-30)))
    frames={k:pd.DataFrame(v) for k,v in [('feature',features),('group',groups),('temporal',temporal),('numerics',verification),
        ('permutation',perm),('variance',struct),('corrections',logs),('resources',times),('asset_digests',artifacts)]}
    data=frames['feature'];stability=[]
    def compare(z,axis,kind,fixed):
        v=z.pivot(index=axis,columns='feature',values='mean_abs')
        for a,b in combinations(v.index,2):
            x=v.loc[a];y=v.loc[b]
            corr=x.rank().corr(y.rank()) if min(x.nunique(),y.nunique())>1 else np.nan
            stability.append(dict(**fixed,dimension=kind,first=a,second=b,rho=corr))
    for (model,unit),z in data.groupby(['model','unit']):
        fixed=dict(model=model,unit=unit)
        for (ref,fold),subset in z.groupby(['reference','fold']):
            compare(subset[~subset.member.isin(['ensemble','tree'])],'member','seed',dict(**fixed,reference=ref,fold=fold))
        pooled=z[z.member.isin(['ensemble','tree'])]
        for ref,q in pooled.groupby('reference'):compare(q,'fold','fold',dict(**fixed,reference=ref))
        for fold,q in pooled.groupby('fold'):compare(q,'reference','reference',dict(**fixed,fold=fold))
    frames['stability']=pd.DataFrame(stability)
    tm=frames['temporal'];tm=tm[(tm.member=='ensemble')&(tm.reference=='mean')]
    lag=tm.groupby(['model','fold','length','lag'],as_index=False).mean_abs.sum()
    lag['fraction']=lag.mean_abs/lag.groupby(['model','fold']).mean_abs.transform('sum')
    frames['lag']=lag
    scores=pd.read_csv(T/'consolidated/master_scores.csv').query("fold==0 and score_population=='development-1008'").set_index('model_id')
    gp=frames['group'];primary=gp[gp.member.isin(['ensemble','tree']) & gp.reference.isin(['mean','native']) & (gp.unit=='forecast')]
    result=[]
    for model,z in primary.query("grouping=='physics total' and group=='all physics'").groupby('model'):
        phase,name=model.split('/')
        label={'XGB':'XGB/tuned/','D4':'D4/tuned/','D2':'D2/tuned/'}[phase]+name
        baseline={'XGB':'XGB/tuned/X1','D4':'D4/tuned/L1','D2':'D1/MLP'}[phase]
        result.append(dict(model=model,baseline=baseline,mean_fold_physics_fraction=z.mass_fraction.mean(),
            **{m+'_pct':100*(scores.loc[label,m]/scores.loc[baseline,m]-1) for m in ['rmse','mae','qlike']}))
    frames['ablation_context']=pd.DataFrame(result)
    interaction=pd.read_csv(T/'xgboost/physics/shap_interactions_pooled.csv')
    frames['archived_interactions']=interaction[interaction.model!='X1'].sort_values(['model','mean_abs_interaction'],ascending=[True,False]).groupby('model').head(5)
    for name,frame in frames.items():
        # Stable row order independent of hash seed.
        sort=[k for k in ('model','fold','member','seed','unit','reference','grouping','group','feature','lag','component','dimension','first','second') if k in frame]
        frame.sort_values(sort,key=lambda s:s.astype(str),kind='stable').to_csv(OUT/(name+'.csv'),index=False)


def figures():
    FIG.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    def data(n):return pd.read_csv(OUT/(n+'.csv'))
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    f=data('feature');g=data('group')
    fig,ax=plt.subplots(figsize=(9,7));q=f.query("member=='tree'").groupby(['feature','model']).mean_abs.mean().unstack()
    im=ax.imshow(q,aspect='auto',cmap='viridis');ax.set_xticks(range(len(q.columns)),q.columns,rotation=45);ax.set_yticks(range(len(q)),q.index)
    fig.colorbar(im,ax=ax,label='Mean absolute TreeSHAP · volatility');save(fig,'tree_features')
    for tag,selection,ref,member in [('tree_families','XGB','native','tree'),('mlp_families','D[12]/','mean','ensemble')]:
        q=g[(g.model.str.contains(selection))&(g.reference==ref)&(g.member==member)&(g.grouping=='family')]
        fig,ax=plt.subplots(figsize=(8,4));q.groupby(['model','group']).mass_fraction.mean().unstack().plot.bar(stacked=True,ax=ax,colormap='viridis')
        ax.set_ylabel('Mean fold attribution-mass share');save(fig,tag)
    t=data('temporal').query("member=='ensemble' and reference=='mean'")
    for model,q in t.groupby('model'):
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        vmax=q.mean_abs.max()
        for ax,(fold,z) in zip(axes.flat,q.groupby('fold')):
            p=z.pivot(index='feature',columns='lag',values='mean_abs')
            im=ax.imshow(p,aspect='auto',vmin=0,vmax=vmax,cmap='viridis');ax.set_yticks(range(len(p)),p.index,fontsize=6)
            ax.set_title(f'Fold {fold}, {len(p.columns)} sessions');ax.set_xlabel('Lag (0 = latest session)');fig.colorbar(im,ax=ax)
        fig.suptitle(model+' · absolute ensemble IG, volatility units')
        fig.savefig(FIG/(model.replace('/','_')+'_lags.pdf'),metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    st=data('stability').query("unit=='forecast'")
    for dim,name in [(['fold','seed'],'rank_stability'),(['reference'],'reference_sensitivity')]:
        q=st[st.dimension.isin(dim)].groupby(['model','dimension']).rho.median().unstack()
        fig,ax=plt.subplots(figsize=(10,4));q.plot.bar(ax=ax);ax.set_ylabel('Median paired Spearman rank correlation');ax.set_ylim(-1,1);save(fig,name)
    fig,ax=plt.subplots();data('variance').pivot(index='fold',columns='component',values='mean_share').plot.bar(stacked=True,ax=ax,colormap='viridis')
    ax.set_ylabel('Mean share of fitted variance');save(fig,'structural_shares')
    q=f.query("unit=='log_correction' and member=='ensemble' and reference=='mean'")
    fig,ax=plt.subplots();q.groupby(['feature','model']).mean_abs.mean().unstack().plot.bar(ax=ax);ax.set_ylabel('Mean absolute IG · dimensionless log multiplier');save(fig,'correction_features')
    q=data('ablation_context')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,(phase,z) in zip(axes,q.groupby(q.model.str.split('/').str[0])):
        ax.scatter(z.mean_fold_physics_fraction,z.rmse_pct,color='#007282')
        for r in z.itertuples():ax.annotate(r.model.split('/')[1],(r.mean_fold_physics_fraction,r.rmse_pct),fontsize=8)
        ax.axhline(0,color='gray',lw=.8);ax.set(title=phase,xlabel='Mean fold physics mass fraction',ylabel='RMSE change (%)')
    save(fig,'attribution_vs_rmse')


if __name__=='__main__':
    aggregate();figures()

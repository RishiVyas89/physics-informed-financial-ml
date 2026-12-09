"""Consolidate archived experiments. No estimator is fitted and no new test is conducted."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from verify_development import DATA_FILE, EXPECTED, folds, load_matched_data, TARGET
from evaluate_physics_combined import FEATURE_SETS as PHYSICS
from evaluate_diffusion_combined import FEATURE_SETS as DIFFUSION
from validate_xgboost_physics import RIDGE
from lstm import CONTROL_WIDTH

ROOT=Path(__file__).resolve().parents[2]
T=ROOT/'results/tables'
D=T/'deep_learning'
X=T/'xgboost'
A=X/'physics'
C=Path(__file__).resolve().parent
PARENT='fb1c48188e0e8d1056f93f70d9317404921ab114'
FEATURES=json.loads((A/'features.json').read_bytes())
BASE=FEATURES['X1']
METRICS=['rmse','mae','qlike']
NA='not reported or not applicable; see source'
J=lambda p:json.loads(p.read_bytes())


def read(p):
    return pd.read_csv(p,float_precision='round_trip')


def rel(p):
    return p.relative_to(ROOT).as_posix()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge_id(label):
    return 'Ridge/'+label


def xgb(n,policy):
    return f'XGB/{policy}/X{n}'


class Registry:
    def __init__(self,dest):
        self.dest=dest
        dest.mkdir(parents=True,exist_ok=True)
        assert digest(DATA_FILE)==EXPECTED
        blocks=[s.assign(fold=f) for f,_,s,_,_ in folds(load_matched_data())]
        self.origins=pd.concat(blocks,ignore_index=True).rename(columns={TARGET:'actual'})
        self.models={}; self.scores={}; self.forecasts={}; self.aliases=[]; self.available={}
        self.pop=[]

    def write(self,name,table):
        pd.DataFrame(table).to_csv(self.dest/(name+'.csv'),index=False,lineterminator='\n')

    def add(self,key,phase,family,label,features,policy,archive,pred,pooled,folds_table,protocol,
            architecture,parameters,regularization,positive=False,structural=False):
        archive=archive.sort_values(['fold','Date']).reset_index(drop=True)
        for col in ['Date','actual','fold','session_position']:
            if col not in archive:continue
            a=archive[col]; b=self.origins[col]
            if col=='Date': a=pd.to_datetime(a)
            if col=='actual':np.testing.assert_allclose(a,b,rtol=0,atol=5e-16)
            else:np.testing.assert_array_equal(a,b)
        y=archive.actual.to_numpy(); p=archive[pred].to_numpy()
        assert len(p)==1008 and np.isfinite(p).all()
        if key in self.forecasts:
            np.testing.assert_allclose(p,self.forecasts[key],rtol=0,atol=2e-14)
            self.aliases.append(dict(source=rel(pooled[0]),label=label,policy=policy,canonical=key,reason='aligned predictions agree'))
        else:
            self.forecasts[key]=p
            physics=[v for v in features if v not in BASE]
            families=[name for prefix,name in [('hurst','DFA Hurst'),('pe','permutation entropy'),('diff','diffusion scaling')] if any(v.startswith(prefix) for v in physics)]
            pop={'D3':'sequence-D3','D4':'sequence-D4'}.get(phase,'snapshot')
            self.models[key]=dict(model_id=key,phase=phase,family=family,configuration=label,features='|'.join(features),
              feature_count=len(features),physics_families='; '.join(families) or 'none',physics_descriptors='|'.join(physics) or 'none',
              architecture=architecture,parameters=parameters,positive_output=positive,structural_guidance=structural,
              regularization=regularization,policy=policy,selection={'tuned':'minimum inner validation RMSE','controlled':'inherited conventional settings','fixed':'prespecified settings','structural':'training-only NNLS'}.get(policy,policy),
              train_population=pop+'/outer_train',validation_population=pop+'/inner_validation',score_population='development-1008',
              origins=1008,folds=4,seeds=5 if family in ('MLP','LSTM','Flat','hybrid') else 0 if family in ('Ridge','structural') else 1,
              source_table=rel(pooled[0]),protocol=rel(protocol),limitation='Repeated development scoring; see population and selection policy.')
        for f in range(5):
            mask=archive.fold.eq(f) if f else np.ones(len(p),bool)
            err=p[mask]-y[mask];ratio=(y[mask]/np.maximum(p[mask],1e-6))**2
            vals=dict(rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),qlike=np.mean(ratio-np.log(ratio)-1),
                      negative_count=sum(p[mask]<0),qlike_floor_count=sum(p[mask]<1e-6))
            path,table=folds_table if f else pooled
            if f and table is not None:table=table[table.fold==f]
            if table is not None:
                assert len(table)==1,(key,f)
                for k in vals:
                    if k in table:
                        np.testing.assert_allclose(vals[k],table.iloc[0][k],rtol=1e-10,atol=2e-14,err_msg=f'{key} {f} {k}')
                        vals[k]=table.iloc[0][k]
            seedcols=[str(s) for s in [42,123,2026,31415,27182]]
            if all(s in archive for s in seedcols) and archive[seedcols].notna().all().all():
                sd=archive.loc[mask,seedcols].std(axis=1).mean()
            else:sd=np.nan
            self.scores.setdefault((key,f),dict(model_id=key,fold=f,n=int(sum(mask)),**vals,seed_dispersion=sd,
                recorded_metrics='|'.join(k for k in vals if table is not None and k in table),
                score_source=rel(path) if table is not None else 'recomputed from aligned development forecast archive',
                score_population='development-1008'))

    def build(self):
        for name,folder,sets,script in [('physics',T/'physics_combined',PHYSICS,'evaluate_physics_combined'),
              ('diffusion',T/'diffusion_combined',DIFFUSION,'evaluate_diffusion_combined'),('pe',T,PHYSICS,'walk_forward_pe')]:
            stem=name+'_walk_forward_';pp=folder/(stem+'pooled.csv');ff=folder/(stem+'folds.csv')
            pred=read(folder/(stem+'predictions.csv'))
            for label,block in pred.groupby('model'):
                feat=sets[label]
                self.add(ridge_id(label),'Ridge','Ridge',label,feat,'tuned',block,'prediction',
                    (pp,read(pp).query('model==@label')),(ff,read(ff).query('model==@label')),ROOT/f'python/{script}.py',
                    'standardized linear Ridge',len(feat)+1,'L2 alpha')
        for policy in ('fixed','tuned'):
            pp=A/('fixed_scores.csv' if policy=='fixed' else 'pooled.csv');ff=A/'folds.csv'
            for label,block in read(A/('fixed_predictions.csv' if policy=='fixed' else 'predictions.csv')).groupby('model'):
                n=int(label[1:])
                self.add(xgb(n,policy),'XGB','XGBoost',label,FEATURES[label],policy,block,'prediction',(pp,read(pp).query('model==@label')),
                    (ff,read(ff).query('model==@label') if policy=='tuned' else None),A/'methodology.md','boosted regression trees','tree-specific; no fixed dense count','depth, shrinkage, child weight and L2')
            path=X/f'xgb_{policy}_pooled.csv';ff=X/f'xgb_{policy}_folds.csv'
            label=read(ff).iloc[0].model
            self.add(xgb(1,policy),'XGB','XGBoost',label,BASE,policy,read(X/f'xgb_{policy}_predictions.csv'),'prediction',
                (path,read(path).query('model==@label')),(ff,read(ff)),A/'methodology.md','trees',NA,'tree regularization')
        # Cross-check the archived feature-matched classical score table, including Ridge QLIKE.
        for _,r in read(A/'matched_scores.csv').iterrows():
            n=int(r.model[1:]);key=ridge_id(RIDGE[n-1]) if r.model.startswith('R') else xgb(n,'tuned')
            rec=self.scores[key,0]
            for col in METRICS+['qlike_floor_count']:
                np.testing.assert_allclose(rec[col],r[col],rtol=1e-10,atol=2e-14)
            if r.model.startswith('R'):
                rec['qlike']=r.qlike;rec['qlike_source']=rel(A/'matched_scores.csv')
            self.aliases.append(dict(source=rel(A/'matched_scores.csv'),label=r.model,policy='matched comparison',canonical=key,reason='archived score copy'))
        self.neural()

    def neural(self):
        sel=J(D/'d1_selected_parameters.json')
        d1=pd.concat([read(D/f'private/d1/fold{f}_forecasts.csv') for f in range(1,5)])
        for i in range(1,6):
            prefix=f'd{i}_'
            def file(n):return D/(prefix+n+'.csv')
            pref={1:'pooled_scores',2:'pooled_scores',3:'pooled',4:'scores',5:'scores'}[i]
            pp=file(pref);ff=file({1:'fold_scores',2:'fold_scores',3:'folds',4:'scores',5:'scores'}[i])
            pt=read(pp);ft=read(ff)
            if 'fold' in pt:pt=pt[pt.fold==0]
            arc=d1 if i==1 else read(D/f'private/d{i}/forecasts.csv')
            protocol=D/'d2_protocol.json' if i==2 else C/(prefix+'protocol.json')
            for _,row in pt.iterrows():
                label=row.get('model',row.get('group'));policy=row.get('phase','tuned')
                mask=ft.get('model',ft.get('group'))==label
                if 'phase' in ft:mask &= ft.phase==policy
                label_col='ensemble'; features=BASE;family='MLP';positive=False;structured=False;reg='AdamW; candidate-specific';params='';arch='feedforward ReLU'
                if i in (1,3) and label in ('MLP','Ridge','XGB fixed','XGB tuned') and not (i==1 and label=='MLP'):
                    key={'MLP':'D1/MLP','Ridge':ridge_id('E0 Conventional'),'XGB fixed':xgb(1,'fixed'),'XGB tuned':xgb(1,'tuned')}[label]
                    if i==3:
                        self.add(key,'D3',family,label,BASE,policy,arc,label,(pp,pt.loc[[row.name]]),(ff,ft[mask]),protocol,arch,NA,reg)
                    else:
                        a=arc.assign(reference=self.forecasts[key])
                        self.add(key,'D1',family,label,BASE,policy,a,'reference',(pp,pt.loc[[row.name]]),(ff,ft[mask]),protocol,arch,NA,reg)
                    continue
                if i==1:
                    block=arc;key='D1/MLP';params=[x['winner']['parameters'] for x in sel.values()]
                elif i==2:
                    block=arc.query('phase==@policy and model==@label');key='D1/MLP' if label=='M1' else f'D2/{policy}/{label}'
                    features=J(protocol)['features'][label];s=read(file('selected')).query('phase==@policy and model==@label').sort_values('fold')
                    params=s.parameters.tolist()
                elif i==3:
                    label_col=label;block=arc.copy()
                    for seed in [42,123,2026,31415,27182]:block[str(seed)]=arc[f'{label}_{seed}']
                    key='D3/'+label;family=label;arch='single-layer LSTM and linear head' if label=='LSTM' else 'flattened sequence and one hidden layer'
                    s=read(file('selected')).query('model==@label').sort_values('fold')
                    params=[4*r.hidden*(8+r.hidden+2)+r.hidden+1 if label=='LSTM' else (8*r.length+2)*CONTROL_WIDTH[r.length,r.hidden]+1 for r in s.itertuples()]
                    if label=='Flat':policy='controlled'
                elif i==4:
                    block=arc.query('phase==@policy and group==@label');key=f'D4/{policy}/{label}';family='LSTM';arch='single-layer LSTM and linear head'
                    features=J(protocol)['features'][label];params=read(file('selected')).query('phase==@policy and group==@label').sort_values('fold').parameters.tolist()
                else:
                    block=arc.query('group==@label');key='D1/MLP' if label=='P0' else 'D5/'+label
                    positive=True;structured=label in ('P2','P3','P4')
                    family='structural' if label=='P2' else 'hybrid' if structured else 'MLP'
                    features=['r','RV5_past','RV22_past'] if label=='P2' else BASE
                    params={'P2':'4','P3':'81 neural + 4 frozen','P4':'81 neural + 4 frozen'}.get(label,'81')
                    arch=J(protocol)['groups'][label];reg={'P1':'none','P2':'NNLS','P3':'bounded correction','P4':'squared log correction','P5':'nonbias weight penalty'}.get(label,'archived')
                    policy='structural' if label=='P2' else 'fixed' if label in ['P1','P3'] else 'tuned'
                self.add(key,'D'+str(i),family,label,features,policy,block,label_col,(pp,pt.loc[[row.name]]),(ff,ft[mask]),protocol,
                    arch,str(params),reg,positive,structured)

    def historical(self):
        hold=read(ROOT/'results/metrics/test_metrics.csv')
        valid=read(T/'validation_results.csv')
        hist=[]
        def add(key,label,family,features,train,val,src,protocol):
            self.models[key]=dict(model_id=key,phase='historical',family=family,configuration=label,
                features='|'.join(features),feature_count=len(features),physics_families='DFA Hurst' if len(features)>8 else 'none',
                physics_descriptors='|'.join(features[8:]) or 'none',architecture=family,parameters=NA,
                positive_output='no imposed positive link',structural_guidance=False,regularization='see source',
                policy='original split',selection='archived validation protocol',train_population=train,
                validation_population=val,score_population='original-holdout',origins=750,folds=1,seeds=NA,
                source_table=rel(src),protocol=rel(protocol),limitation='aggregate-only historical comparison')
        for r in hold.itertuples():
            label=r.model; key='historical/'+label
            features={'naive':['RV5_past'],'train_mean':[],'HAR_OLS':['abs_r','RV5_past','RV22_past']}.get(label,BASE)
            add(key,label,label,features,'historical/train+val','historical/val',ROOT/'results/metrics/test_metrics.csv',ROOT/'python/02_train_baselines.py')
            hist.append(dict(model_id=key,population='original-holdout',n=750,rmse=r.RMSE,mae=r.MAE,qlike=r.QLIKE,
                             source='results/metrics/test_metrics.csv'))
            v=valid[valid.model==label].iloc[0]
            self.scores[key,'val']=dict(model_id=key,fold=0,n=556,rmse=v.val_RMSE,mae=v.val_MAE,qlike=np.nan,
                                     score_population='historical/val',score_source=rel(T/'validation_results.csv'))
        doc=ROOT/'docs/hurst_results.md'
        import re
        parsed=re.findall(r'^\| (RMSE|MAE|QLIKE) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)',doc.read_text(),re.M)
        assert len(parsed)==3
        for j,label in enumerate(['conventional','absolute-Hurst']):
            key='Hurst-holdout/'+label
            add(key,label,'Ridge',BASE if j==0 else FEATURES['X3'],'Hurst/train+val','Hurst/val',doc,ROOT/'python/evaluate_hurst_holdout.py')
            hist.append(dict(model_id=key,population='original-holdout',n=750,source=rel(doc),**{v[0].lower():float(v[j+1]) for v in parsed}))
        for v in hist:self.scores[v['model_id'],'holdout']=dict(**v,fold=0,score_population=v['population'],score_source=v['source'])
        self.write('historical_holdout',hist)

    def populations(self):
        for r in read(T/'split_definition.csv').itertuples():
            self.pop.append(dict(population='historical/'+r.split,n=r.rows,start=r.start,end=r.end,source='split_definition.csv'))
        for part,n in [('train',1947),('val',556),('train+val',2503)]:
            self.pop.append(dict(population='Hurst/'+part,n=n,source='evaluate_hurst_holdout.py'))
        self.pop.extend([dict(population='historical/train+val',n=2985,source='split_definition.csv'),
                         dict(population='original-holdout',n=750,source='split_definition.csv'),
                         dict(population='matched-development',n=2502,source='verify_development.py'),
                         dict(population='development-1008',n=1008,start=self.origins.Date.min().date(),end=self.origins.Date.max().date(),
                              missing_sessions=int(np.diff(self.origins.session_position).sum()-1007),source='aligned development archives')])
        for i in (3,4):
            eligibility=read(D/f'd{i}_eligibility.csv').drop_duplicates(['fold','partition'])
            for r in eligibility.itertuples():
                for name in (['snapshot','sequence-D3'] if i==3 else ['sequence-D4']):
                    self.pop.append(dict(population=name+'/'+r.partition,fold=r.fold,n=r.common if name!='snapshot' else r.original,
                        original=r.original,purged_sessions=5,source=f'd{i}_eligibility.csv'))
        self.pop.extend([dict(population='early Hurst/'+part,n=np.nan,source='stdout-only walk_forward_hurst.py; exact mapping unavailable') for part in ('outer_train','inner_validation')])
        self.write('population_registry',self.pop)
        definitions=[]
        for name,formula in zip(BASE,['log(C_t/C_{t-1})','r_{t-1}','r_{t-2}','abs(r_t)','sqrt(sum last 5 r²)','sqrt(sum last 22 r²)','sample SD last 20 returns (ddof=1)','log(C_t/C_{t-10})'],strict=True):
            definitions.append(dict(feature=name,definition=formula,alignment='known at close t',source='python/01_prepare_ml_data.py'))
        for name in FEATURES['X10'][8:]:
            if name.startswith('hurst'):
                formula='DFA slope on '+('absolute' if 'abs' in name else 'signed')+' returns; window '+name.split('_')[-1]
                alignment='trailing window ending at t';source='python/build_hurst_features.py'
            elif name.startswith('pe'):
                formula='normalized ordinal entropy on '+('absolute' if 'abs' in name else 'signed')+' returns; window and embedding dimension in feature name'
                alignment='rolling window lagged one session';source='docs/permutation_entropy_results.md'
            else:
                formula='log MSD versus log lag slope; '+('centered' if 'centered' in name else 'raw')+' displacements; trailing window in feature name'
                alignment='rolling window lagged one session';source='docs/diffusion_scaling_results.md'
            definitions.append(dict(feature=name,definition=formula,alignment=alignment,source=source))
        definitions.append(dict(feature=TARGET,definition='sqrt(sum of squared log returns from t+1 through t+5)',alignment='future label; unannualized decimal volatility; final five labels retained as supplied',source='python/01_prepare_ml_data.py'))
        self.write('feature_dictionary',definitions)

    def compare(self):
        pooled=pd.DataFrame([v for (k,f),v in self.scores.items() if f==0]).set_index('model_id')
        physics={tuple(feat):name for name,feat in {**PHYSICS,**DIFFUSION}.items()}
        controls={'Ridge/tuned':ridge_id('E0 Conventional'),'XGB/tuned':xgb(1,'tuned'),'XGB/fixed':xgb(1,'fixed'),
            'MLP/tuned':'D1/MLP','MLP/controlled':'D1/MLP','LSTM/tuned':'D4/tuned/L1','LSTM/controlled':'D4/tuned/L1'}
        rows=[]
        for arm,base in controls.items():
            for features,name in physics.items():
                if features==tuple(BASE):continue
                ids=[k for k,v in self.models.items() if v['phase'] in ('Ridge','XGB','D2','D4') and
                     v['family'].replace('XGBoost','XGB')+'/'+v['policy']==arm and set(v['features'].split('|'))==set(features)]
                assert len(ids)<=1
                rec=dict(family_policy=arm,augmentation=name,baseline=base,model_id=ids[0] if ids else '',status='evaluated' if ids else 'not evaluated')
                if ids:
                    for m in METRICS:rec[m+'_pct']=100*(pooled.loc[ids[0],m]/pooled.loc[base,m]-1)
                rows.append(rec)
        self.write('physics_augmentation_matrix',rows)
        representative=[ridge_id('E0 Conventional'),xgb(1,'tuned'),'D1/MLP','D3/LSTM','D3/Flat','D4/tuned/L1','D5/P2','D5/P4','D5/P5']
        groups={'all aligned':list(pooled.index),'representative':representative,'D5':['D1/MLP']+[f'D5/P{i}' for i in range(1,6)],
            'conventional':[k for k in pooled.index if self.models[k]['physics_families']=='none' and not self.models[k]['structural_guidance']],
            'physics augmented':[k for k in pooled.index if self.models[k]['physics_families']!='none'],
            'deep learning':[k for k in pooled.index if self.models[k]['family'] in ('MLP','LSTM','Flat','hybrid')]}
        boards=[]
        for scope,ids in groups.items():
            for m in METRICS:
                s=pooled.loc[ids,m].sort_values();boards.extend(dict(scope=scope,metric=m,rank=rank,model_id=k,value=s[k],
                    training=self.models[k]['train_population'],policy=self.models[k]['policy']) for k,rank in s.rank(method='min').items())
        self.write('model_leaderboards',boards)

    def evidence(self):
        dm=[];ci=[]
        refmap={'MLP':'D1/MLP','Ridge':ridge_id('E0 Conventional'),'XGB fixed':xgb(1,'fixed'),'XGB tuned':xgb(1,'tuned')}
        def contrast(phase,r):
            if phase in ('physics','diffusion'):return ridge_id(r.model),ridge_id(r.get('reference','E0 Conventional'))
            if phase=='XGB':
                ref=r.reference
                return xgb(int(r.model[1:]),'tuned'),ridge_id(RIDGE[int(ref[1:])-1]) if ref.startswith('R') else xgb(int(ref[1:]),'tuned')
            if phase=='D1':return 'D1/MLP',refmap[r.reference]
            if phase=='D2':return 'D2/tuned/'+r.model,'D1/MLP'
            if phase=='D3':return 'D3/LSTM',refmap[r.reference]
            if phase=='D4':return 'D4/tuned/'+r.group,'D4/tuned/L1'
            return 'D5/P4','D5/'+r.group
        for phase in ('physics','diffusion','XGB','D1','D2','D3','D4','D5'):
            legacy=phase in ('physics','diffusion')
            for kind in ['dm','bootstrap']:
                path=(T/(phase+'_combined')/(phase+'_'+('dm_tests' if kind=='dm' else kind)+'_dev.csv') if legacy else
                      A/(kind+'.csv') if phase=='XGB' else D/(phase.lower()+'_'+kind+'.csv'))
                for _,r in read(path).iterrows():
                    a,b=contrast(phase,r)
                    info=dict(family=phase,model_id=a,reference=b,population='development-1008',source=rel(path))
                    if kind=='dm':
                        loss=r.get('loss',r.get('metric_loss',r.get('metric'))).lower()
                        stat=r.get('dm_statistic',r.get('statistic',r.get('dm')))
                        adj=r.get('p_holm',r.get('p_holm_global',np.nan))
                        dm.append(dict(**info,status='exploratory secondary' if legacy else 'prespecified development family',
                          loss='SE' if loss in ('mse','se','rmse') else 'AE' if loss in ('mae','ae') else 'variance QLIKE',
                          lag=r.get('lag',r.get('hac_lag')),statistic=stat,raw_p=r.get('p',r.get('p_value')),adjusted_p=adj,
                          direction='lower' if stat<0 else 'higher' if stat>0 else 'equal',significant=(adj<.05) if pd.notna(adj) else None,
                          adjustment='none recorded' if legacy else 'Holm within phase',hac='Bartlett; row lags' if legacy else 'Bartlett; session lags'))
                    else:
                        for m in (['rmse','mae'] if legacy else [r.metric.lower()]):
                            x=self.scores[a,0][m];y=self.scores[b,0][m]
                            lo=r.get('lower',r.get(m+'_ci_lower'));hi=r.get('upper',r.get(m+'_ci_upper'))
                            ci.append(dict(**info,metric=m,block=r.get('block',r.get('block_length')),estimate=100*(x/y-1) if legacy else x-y,
                                units='percent' if legacy else 'metric difference',lower=lo,upper=hi,direction='lower' if hi<0 else 'higher' if lo>0 else 'includes zero',
                                interpretation='pointwise 95%; conditional on fitted forecasts',segments='within fold' if legacy else 'contiguous sessions within fold'))
        for r in read(ROOT/'results/metrics/dm_tests.csv').itertuples():
            for m in ['SE','QLIKE']:
                stat=getattr(r,'DM_'+m)
                dm.append(dict(family='historical conventional',model_id='historical/'+r.model,reference='historical/naive',
                    population='original-holdout',status='historical descriptive',loss=m,lag=5,hac='Newey-West row lags',
                    statistic=stat,raw_p=getattr(r,'p_'+m),adjustment='none recorded',direction='lower' if stat<0 else 'higher',
                    source='results/metrics/dm_tests.csv'))
        for loss,pval,direction in [('SE',.3933,'lower'),('AE',.1246,'lower'),('variance QLIKE',.0301,'higher')]:
            dm.append(dict(family='historical Hurst',model_id='Hurst-holdout/absolute-Hurst',reference='Hurst-holdout/conventional',
                population='original-holdout',status='historical descriptive',loss=loss,lag=4,hac='paired horizon-5 DM',
                raw_p=pval,adjustment='Holm across three; adjusted values unpublished',significant=False,direction=direction,source='docs/hurst_results.md'))
        self.write('statistical_evidence',dm);self.write('bootstrap_evidence',ci)

    def resources(self):
        import sqlite3
        import torch
        import xgboost as xgb_library
        dbcounts={}
        for i,file,table in [(2,'fits.sqlite3','fits'),(3,'training.sqlite3','records'),(4,'fits.sqlite3','records'),(5,'fits.sqlite3','records')]:
            path=D/f'private/d{i}'/file
            with sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
                dbcounts[i]=db.execute('select count(*) from '+table).fetchone()[0]
        d1=J(D/'d1_reproducibility.json')['counts'];d2=J(D/'d2_reproducibility.json')['counts']
        d3=J(D/'d3_reproducibility.json');d4=J(D/'d4_reproducibility.json');d5=J(D/'d5_audit.json')
        workloads=[]
        def row(phase,inner,outer,candidates,audits,source,**kw):
            workloads.append(dict(phase=phase,inner_training=inner,final_models=outer,original_fits=inner+outer,
                candidate_fold_evaluations=candidates,targeted_refits=audits,source=source,**kw))
        assert 'D1 regenerated all 320 inner fits' in (D/'private/d01_approval.md').read_text(encoding='utf-8-sig')
        row('D1',d1['inner'],d1['outer'],d1['candidates'],40,'d1_reproducibility.json; d1_audit.md',reloads=20,full_clean_reproduction=340,
            timing='607.27 s inner searches including bookkeeping; 29.92 s outer fits')
        row('D2',d2['inner'],d2['outer'],len(read(D/'d2_configuration_scores.csv')),27,'d2_reproducibility.json; d2_audit.md',
            reloads=360,full_clean_reproduction=3240,timing='5761.5 s inner + 182.5 s tuned outer + 396.1 s controlled outer fit timers')
        row('D3',340,40,len(read(D/'d3_configuration_scores.csv')),d3['record_counts']['independent_replay'],'d3_audit.md; d3_reproducibility.json',
            reloads=40,timing='runner wall seconds: '+str([round(r['wall_seconds'],2) for r in d3['runner_resources']]),
            peak_runner_MiB=max(r['peak_MiB'] for r in d3['runner_resources']),clean_subset_in_targeted=5)
        row('D4',1600,180,len(read(D/'d4_rankings.csv')),d4['refits'],'d4_audit.md; d4_runtime_diagnostic.md',reloads=180,
            timing='30333.72–30364.22 s original workers including standby; audit runners 82.84 + 21.07 s; awake cost unavailable',
            peak_runner_MiB=d4['peak_runner_MiB'],clean_subset_in_targeted=6)
        runs=d5['runs']
        row('D5',160,80,len(read(D/'d5_rankings.csv')),len(d5['audit_keys']),'d5_audit.json',reloads=80,deterministic_solves=8,
            timing='runner wall seconds: '+str([round(r['end']-r['start'],2) for r in runs]),
            process_cpu_seconds_original=runs[0]['cpu'],peak_runner_MiB=max(r['peak_MiB'] for r in runs),clean_subset_in_targeted=2)
        assert [v['original_fits'] for v in workloads][1:]==[dbcounts[i]-(8 if i==5 else 0) for i in (2,3,4,5)]
        n=len(read(X/'xgb_tuning_trials.csv'))+len(read(A/'trials.csv'))
        row('XGB tuned',n,40,n,40,'physics/audit.md; xgb_tuning_trials.csv; physics/trials.csv',timing='40 winner-inner audit refits; other diagnostics separately documented')
        row('XGB fixed',0,40,0,40,'physics/audit.md',timing='Includes X0 reused as fixed conventional; archive checks also separately replayed X0 and X1')
        # Per-script execution counts are distinct from the number of unique prediction vectors.
        for phase,nmodel in [('PE',4),('physics',9),('diffusion',10)]:
            row('Ridge '+phase,nmodel*4*8,nmodel*4,nmodel*4*8,None,'walk_forward_pe.py and corresponding fold tables',
                timing='protocol-derived executions; repeated baseline configurations across scripts; no disjoint historical total claimed')
        workloads.append(dict(phase='D0',original_fits=0,source='d0_report.md',timing='environment and synthetic smoke only'))
        for row_ in workloads:
            row_['synthetic_accounting']='outside original financial fit total; complete historical execution count unavailable'
            row_['setup_reporting']='not separately measured'
        self.write('computational_workload',workloads)
        self.write('synthetic_workload',[
            dict(phase='D0',recorded_units=len(J(D/'d0_manifest.json')['smoke']),unit='fresh process smoke receipts',source='d0_manifest.json'),
            dict(phase='D1/D2',recorded_units=None,unit='adversarial synthetic suites; historical fit-level count unavailable',source='d1_audit.md; d2_audit.md'),
            *[dict(phase=f'D{i}',recorded_units=len(read(D/f'd{i}_synthetic_benchmark.csv')),unit='timed synthetic benchmark cells; warm-up and three measured epochs per cell',source=f'd{i}_synthetic_benchmark.csv') for i in (3,4)],
            dict(phase='D5',recorded_units=len(J(D/'d5_synthetic.json')['runs']),unit='reported synthetic regression cells; additional leakage/replay checks excluded',source='d5_synthetic.json')])
        assets=[]
        def asset(family,availability,n,check,features,background,method,source):
            assets.append(dict(family=family,availability=availability,count=n,compatibility_check=check,feature_order=features,
                permitted_background=background,proposed_method=method,reconstruction=source))
        models=list((ROOT/'results/models/deep_learning/d1').glob('*.pt'))
        assert len(models)==20
        state=torch.load(models[0],map_location='cpu',weights_only=True)
        asset('D1','saved outer models and train scalers',20,'one weights-only container read; keys: '+','.join(sorted(state)),
              'd1_protocol.json','outer training snapshot','seed-level signed gradients then ensemble aggregation','mlp.py')
        boosters=sorted(A.glob('*.ubj'));assert len(boosters)==36
        tree=xgb_library.Booster();tree.load_model(boosters[0]);assert tree.num_features()==len(FEATURES[boosters[0].stem.split('_')[0]])
        asset('XGBoost tuned X2–X10','saved fold boosters; existing importance and interaction aggregates',36,'one native booster parsed; input width checked',
              'features.json','restore fold-specific training background only','review archived TreeSHAP and background dependence','evaluate_xgboost_physics.py')
        asset('XGBoost X0/X1 and fixed controls','forecast archives; no separate boosters identified in physics archive',0,'no model regenerated',
              'features.json','outer training','archived outputs only where booster missing','walk_forward_xgboost.py')
        asset('Ridge development','forecasts and selected alpha; no archived fitted scaler/coefficient pair identified',0,'aggregate tables and prediction archives available',
              'physics and diffusion FEATURE_SETS','restore corresponding outer training rows','exact standardized coefficient times centered input requires saved parameters; defer if absent','walk_forward_pe.py')
        for i,n,feature,method,src in [(2,360,'d2_protocol.json','seed-level grouped gradients','mlp.py'),(3,40,'sequence maps and D3 protocol','grouped lag-by-feature gradients; distinguish recurrence and flattened control','lstm.py'),
                 (4,180,'common maps and D4 protocol','lag-window grouped sensitivity at common origins','lstm_d4.py'),
                 (5,80,'D5 protocol; raw structural versus standardized neural branch','exact variance shares and multiplicative correction before neural attribution','structured_d5.py')]:
            asset('D'+str(i),'saved final states, training preprocessing and forecast archive',n,'read-only database key count; historical reload audit',
                  feature,'recover train-only snapshot/statistics and map; no new background selected',method,src)
        self.write('explainability_asset_inventory',assets)

    def finish(self):
        # The earlier Hurst script printed scores; no per-origin development export in its protocol.
        for name,feat in [('conventional',BASE),('all',FEATURES['X2']),('signed',PHYSICS['E1 Signed Hurst']),('absolute',FEATURES['X3'])]:
            key='early-Hurst/'+name
            self.models[key]=dict(self.models[ridge_id('E0 Conventional')],model_id=key,phase='early Hurst',configuration=name,
                features='|'.join(feat),feature_count=len(feat),parameters=len(feat)+1,physics_families='DFA Hurst' if name!='conventional' else 'none',
                physics_descriptors='|'.join(feat[8:]) or 'none',train_population='early Hurst/outer_train',validation_population='early Hurst/inner_validation',
                score_population='early Hurst development; exact mapping unavailable',protocol='python/walk_forward_hurst.py',source_table='docs/hurst_results.md',
                limitation='stdout-only experiment; membership relative to later complete-case data unverified')
            if name in ('conventional','absolute'):
                self.scores[key,'early']=dict(model_id=key,fold=0,n=1008,rmse=.014593 if name=='conventional' else .014537,
                    score_population='early Hurst development; exact mapping unavailable',score_source='docs/hurst_results.md')
        for v in self.models.values():
            if v['model_id']=='D5/P2':v['validation_population']='not selected; deterministic training-only fit'
            if v['model_id']=='D3/Flat':v['selection']='inherits LSTM fold settings; own seed-specific stopping'
            v['configuration_role']=('archived historical' if v['phase'] in ('historical','early Hurst') else
                'structural baseline' if v['model_id']=='D5/P2' else 'structured hybrid' if v['structural_guidance'] else
                'physics augmentation' if v['physics_families']!='none' else 'matched conventional baseline' if v['phase']=='D4' else
                'positive neural control' if v['phase']=='D5' else 'conventional')
        for v in self.scores.values():
            v['missing_reason']=('historical aggregate published only listed metrics/counts; no observation access' if v.get('score_population')!='development-1008'
                else 'seed dispersion unavailable for non-ensemble or deterministic model' if pd.isna(v['seed_dispersion']) else 'none')
        self.write('model_registry',self.models.values());self.write('master_scores',self.scores.values())
        self.write('model_aliases',self.aliases)
        self.write('research_claims_matrix',[
           dict(claim=a,experiment=b,evidence=c,qualification=d,population=e,evidence_strength=f,permitted=g,prohibited=i,source=s)
           for a,b,c,d,e,f,g,i,s in [
           ('Descriptors measure different fluctuation properties','DFA, ordinal entropy, displacement scaling','distinct estimands; synthetic-system and finite-sample checks','shared rolling returns and estimator bias','synthetic and training','mathematical definition and empirical diagnostics','complementary descriptions','independent latent processes','docs/permutation_entropy_results.md; docs/diffusion_scaling_results.md'),
           ('Some augmentations lower forecast loss','XGB tuned absolute Hurst','RMSE −3.56%; QLIKE −21.67%','zero of 228 Holm rejections','development-1008','numerical','loss-specific improvement','confirmed superiority','xgboost/physics/results.md'),
           ('Augmentation is inconsistent','D2 and D4','42 D2 rejections favor conventional; D4 diffusion RMSE −0.12%','D4 diffusion MAE and QLIKE rise','development-1008','mixed across protocols','report within-phase effects','universal feature benefit','d2_results.md; d4_results.md'),
           ('More complexity need not improve forecasts','D3 versus references','Ridge RMSE lower; D3 MAE below MLP','control only approximately parameter matched','development-1008','descriptive','architecture alone insufficient','causal recurrence effect','d3_results.md'),
           ('Shrinkage helps one QLIKE contrast','D5 P4 versus P3','QLIKE −3.01%; Holm rejection at four bandwidths','RMSE +0.81%; bandwidths share forecasts','development-1008','within-family adjusted','specific loss benefit','four independent discoveries','d5_results.md'),
           ('Positive MLPs are competitive','D5 P1/P5','P5 lower pooled losses than P4','no P4–P5 Holm rejection; P0 search differs','development-1008','descriptive','positive models competitive','positivity causes improvement','d5_scores.csv'),
           ('Multiscale baseline scores well under QLIKE','D5 P2','pooled QLIKE 0.541060','P5 lower RMSE and MAE','development-1008','descriptive','strong QLIKE within D5','optimal expected volatility forecast','d5_scores.csv'),
           ('Attribution is model-dependent','TreeSHAP and D5 NNLS','additive predictions or fitted variance shares','correlated predictors; square root nonlinear','development-1008','model identity','describe fitted contributions','identified physical mechanisms','xgboost/physics/shap_importance.csv; d5_contributions.csv')]])


def figures(dest,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    def export(fig,name):
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    leaders=read(dest/'model_leaderboards.csv')
    for m in METRICS:
        v=leaders.query("scope=='representative' and metric==@m").sort_values('value',ascending=False)
        fig,ax=plt.subplots(figsize=(7,4.5));ax.barh(v.model_id,v.value,color='#267789')
        ax.set(xlabel=m.upper()+(' · decimal five-session volatility' if m!='qlike' else ' · variance loss'),title='Representative development forecasts · descriptive')
        export(fig,'representative_'+m)
    v=read(dest/'physics_augmentation_matrix.csv')
    for cols,title,file in [(['rmse_pct'],'RMSE change (%)','augmentation_matrix'),(['mae_pct','qlike_pct'],'Within-protocol changes (%)','family_differences')]:
        fig,axes=plt.subplots(1,len(cols),figsize=(8*len(cols),7),squeeze=False)
        for ax,col in zip(axes.flat,cols):
            pivot=v.pivot(index='augmentation',columns='family_policy',values=col)
            im=ax.imshow(np.ma.masked_invalid(pivot.to_numpy()),cmap='RdBu_r',vmin=-20,vmax=20,aspect='auto')
            for i,j in np.ndindex(pivot.shape):
                value=pivot.iloc[i,j]
                label='—' if pd.isna(value) else f'{value:.1e}' if abs(value)>10000 else f'{value:.1f}'
                ax.text(j,i,label,ha='center',va='center',fontsize=7,color='white' if abs(value)>12 else 'black')
            ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=40,ha='right')
            ax.set_yticks(range(len(pivot)),pivot.index)
            ax.set_title(title+' · '+col.split('_')[0].upper());fig.colorbar(im,ax=ax,shrink=.6,label='Color clipped at ±20%; text shows value')
        fig.tight_layout();export(fig,file)
    dm=read(dest/'statistical_evidence.csv').dropna(subset=['adjusted_p'])
    counts=dm.groupby('family').adjusted_p.agg(tests='size',rejections=lambda x:(x<.05).sum())
    fig,ax=plt.subplots(figsize=(7,4));counts.plot.bar(ax=ax,color=['#6299ad','#b45f30']);ax.set(ylabel='Archived tests',title='Holm families · bandwidths are sensitivity checks');export(fig,'archived_evidence')
    w=read(dest/'computational_workload.csv');w=w[w.phase.isin(['D1','D2','D3','D4','D5'])]
    fig,ax=plt.subplots(figsize=(7,4));w.set_index('phase')[['inner_training','final_models']].plot.bar(stacked=True,ax=ax,color=['#417e93','#e19d45']);ax.set(ylabel='Original financial neural fits',title='Walk-forward training workload');export(fig,'neural_workload')
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for m,ax in zip(METRICS,axes):
        z=leaders.query("scope=='D5' and metric==@m").sort_values('model_id')
        ax.bar(['P0' if k=='D1/MLP' else k[-2:] for k in z.model_id],z.value,color='#267789');ax.set_title(m.upper())
    fig.suptitle('D5 · pooled five-session forecasts, 1,008 origins');fig.tight_layout();export(fig,'d5_comparison')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-root',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    dest=args.output_root/'tables/consolidated';out=args.output_root/'figures/consolidated'
    r=Registry(dest);r.build();r.historical();r.populations();r.compare();r.evidence();r.resources();r.finish()
    figures(dest,out)
    hashes={p.relative_to(args.output_root).as_posix():digest(p) for p in [*sorted(dest.glob('*.csv')),*sorted(out.glob('*.pdf'))]}
    (dest/'d6a_reproducibility.json').write_text(json.dumps(dict(parent=PARENT,snapshot_sha256=EXPECTED,
        metric_tolerance=dict(rtol=1e-10,atol=2e-14),target_alignment_atol=5e-16,alias_forecast_atol=2e-14,
        generator_sha256=digest(Path(__file__)), aggregate_sha256=hashes),indent=2)+'\n')
    print('Consolidated',len(r.forecasts),'aligned models;',len(r.models),'registry entries.')


if __name__=='__main__':
    main()

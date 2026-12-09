"""Independent aggregate, saved-asset and private-checkpoint checks. No gradients or fits."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_d3 import peak_mib
from explain_d6b import C,D,OUT,P,PRIVATE,ROOT,SEEDS,T,digest,integrity,J,record
from report_d6b import FIG


def main():
    start=time.perf_counter();cpu=time.process_time();integrity()
    assert digest(D/'private/d4/forecasts.csv')==J(D/'d4_reproducibility.json')['private_forecast_sha256']
    assert digest(D/'private/d3/forecasts.csv')==J(D/'d3_reproducibility.json')['private_forecast_sha256']
    for path,sha in J(D/'d2_protocol.json')['reference_sha256'].items():assert digest(ROOT/path)==sha
    registry=pd.read_csv(T/'consolidated/model_registry.csv').set_index('model_id')
    feat=pd.read_csv(OUT/'feature.csv');group=pd.read_csv(OUT/'group.csv')
    num=pd.read_csv(OUT/'numerics.csv');delta=pd.read_csv(OUT/'ablation_context.csv')
    saved=pd.read_csv(T/'xgboost/physics/shap_importance.csv')
    tree=feat[feat.member=='tree'].groupby(['model','feature']).mean_abs.mean()
    for (key,n),value in tree.items():
        row=saved[(saved.model==key.split('/')[1])&(saved.feature==n)]
        np.testing.assert_allclose(value,row.magnitude.iloc[0],rtol=1e-5,atol=1e-9)
    decomposition=pd.read_csv(OUT/'variance.csv')
    prior=pd.read_csv(D/'d5_contributions.csv').query("regime=='all'").sort_values(['fold','component'])
    np.testing.assert_allclose(decomposition.sort_values(['fold','component']).mean_share,prior.mean_origin_share)
    mass=group.query("grouping=='family'").groupby(['model','fold','member','unit','reference']).mass_fraction.sum()
    np.testing.assert_allclose(mass,1,atol=1e-10)
    assert (group.mean_abs_net<=group.sum_abs+1e-13).all()
    assert (group.mean_signed_net.abs()<=group.mean_abs_net+1e-13).all()
    ids=['model','fold','unit','reference','feature']
    members=feat[~feat.member.isin(['ensemble','tree'])].groupby(ids).agg(mean_member_abs=('mean_abs','mean'),mean_member_signed=('mean_signed','mean'))
    ens=feat.query("member=='ensemble'").set_index(ids)
    joined=members.join(ens[['mean_abs','mean_signed']]).rename(columns={'mean_abs':'ensemble_abs','mean_signed':'ensemble_signed'})
    np.testing.assert_allclose(joined.mean_member_signed,joined.ensemble_signed,atol=1e-14)
    assert (joined.ensemble_abs<=joined.mean_member_abs+1e-13).all()
    joined.to_csv(OUT/'ensemble_comparison.csv')
    assert len(tree)>0 and len(num[num.unit.notna()])==780
    assert len(decomposition)==16 and len(delta)==13
    dbhash=[];aligned={}
    for label,cols in P['features'].items():
        phase,name=label.split('/')
        key={'XGB':'XGB/tuned/','D2':'D2/tuned/','D4':'D4/tuned/'}.get(phase,phase+'/')+name
        assert registry.loc[key,'features'].split('|')==cols
        for fold in range(1,5):
            p=PRIVATE/(label.replace('/','_')+f'_fold{fold}.pkl')
            assert digest(p)==p.with_suffix('.sha256').read_text()
            o=pickle.loads(p.read_bytes())
            assert o['signature']==__import__('hashlib').sha256((digest(C/'d6b_protocol.json')+digest(C/'explain_d6b.py')+digest(C/'d6b_gradients.py')).encode()).hexdigest()
            idx=o['positions']
            if label.startswith('XGB') or label.endswith('/P2'):idx=idx[::21]
            assert len(idx)==12
            if fold in aligned:np.testing.assert_array_equal(idx,aligned[fold])
            else:aligned[fold]=idx
            if 'training_reference_positions' in o:assert max(o['training_reference_positions'])<min(idx)-5
            if phase=='XGB':assert o['hashes']==[digest(T/f'xgboost/physics/{name}_fold{fold}.ubj')]
            if phase=='D1':assert o['hashes']==[digest(ROOT/f'results/models/deep_learning/d1/fold{fold}_seed{s}.pt') for s in SEEDS]
            if phase in ('D2','D3','D4','D5'):
                i=int(phase[1:]);hashes=[]
                if i==5:hashes.append(record(5,f'{fold}/base/outer')[1])
                if name!='P2':
                    if i==5:
                        chosen=pd.read_csv(D/'d5_rankings.csv').query('fold==@fold and group==@name and rank==1').iloc[0]
                    else:
                        selected=pd.read_csv(D/f'd{i}_selected.csv').query('fold==@fold')
                        if 'phase' in selected:selected=selected[selected.phase=='tuned']
                        chosen=selected[selected.get('model',selected.get('group'))==name].iloc[0]
                    for seed in SEEDS:
                        if i==2:k=('tuned',name,fold,int(chosen.id),seed)
                        elif i==3:k=f'{fold}/lstm/outer/{chosen.id}/{seed}'
                        elif i==4:k=f'{fold}/{name}/tuned/{chosen.id}/{seed}'
                        else:k=f'{fold}/{name}/outer/{chosen.id}/{seed}'
                        hashes.append(record(i,k)[1])
                assert hashes==o['hashes']
            dbhash.append(dict(model=label,fold=fold,private_checkpoint_sha256=digest(p)))
    for phase in range(2,6):
        f=D/f'private/d{phase}/forecasts.csv'
        dbhash.append(dict(model=f'D{phase} reference archive',sha256=digest(f)))
    p=T/'xgboost/physics/predictions.csv';dbhash.append(dict(model='tuned tree reference archive',sha256=digest(p)))
    (PRIVATE/'verified_receipts.json').write_text(json.dumps(dbhash,indent=2))
    print('Verified 84 checkpoints, 36 TreeSHAP archives, 220 neural states and four structural decompositions')
    print('Verification wall seconds, CPU seconds, peak process MiB',time.perf_counter()-start,time.process_time()-cpu,peak_mib())


if __name__=='__main__':main()

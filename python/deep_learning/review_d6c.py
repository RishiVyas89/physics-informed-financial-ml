"""Reconcile D6-B labels and review only the 13 flagged IG cases."""
import argparse
from itertools import combinations
import json
import pickle
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import explain_d6b as attribution
from d6b_gradients import integrate
from robustness_d6c import AREA, ATTR, CON, D, LOCAL, audit_inputs, digest, folds, load_matched_data, peak_mib, read, write_tables
from verify_development import DATA_FILE


def model_id(label):
    phase, name = label.split('/')
    return f'{phase}/tuned/{name}' if phase in ('XGB', 'D2', 'D4') else label


def mapping():
    scores = read(CON/'master_scores.csv').query("fold==0 and score_population=='development-1008'").set_index('model_id')
    reg = read(CON/'model_registry.csv').set_index('model_id')
    matrix = read(CON/'physics_augmentation_matrix.csv').query("status=='evaluated'").set_index('model_id')
    context = read(ATTR/'ablation_context.csv')
    d2 = read(D/'d2_pooled_scores.csv').set_index(['phase','model'])
    selected = read(D/'d2_selected.csv').query("model=='M10'").sort_values(['phase', 'fold'])
    trial = read(D/'d2_trials.csv')
    # The audited selections and checkpoint IDs must agree with the tuned score label.
    assert len(selected) == 8 and selected.groupby('phase').fold.nunique().eq(4).all()
    source_sha = digest(D/'private/d2/forecasts.csv')
    for r in selected.query("phase=='tuned'").itertuples():
        ids = trial.query('model == @r.model and fold == @r.fold and id == @r.id')
        assert set(ids.seed) == set(attribution.SEEDS)
        expected = [attribution.record(2, ('tuned', 'M10', r.fold, int(r.id), seed))[1] for seed in attribution.SEEDS]
        evidence = read(ATTR/'asset_digests.csv').query('model == "D2/M10" and fold == @r.fold').sort_values('component')
        assert evidence.sha256.tolist() == expected
    for r in context.itertuples():
        name = model_id(r.model)
        assert r.baseline == matrix.loc[name, 'baseline'] and reg.loc[name, 'policy'] == 'tuned'
        for k in ('rmse','mae','qlike'):
            value = 100*(scores.loc[name,k]/scores.loc[r.baseline,k]-1)
            np.testing.assert_allclose(value, [getattr(r,k+'_pct'),matrix.loc[name,k+'_pct']], atol=2e-10, rtol=0)
    for policy in ('tuned', 'controlled'):
        np.testing.assert_allclose(scores.loc[f'D2/{policy}/M10','rmse'], d2.loc[policy,'M10'].rmse, rtol=1e-12)
    np.testing.assert_allclose(scores.loc['D1/MLP','rmse'], d2.loc['tuned','M1'].rmse, rtol=1e-12)
    assert not np.isclose(d2.rmse_pct, 16.68, rtol=0, atol=.02).any()
    context.insert(1,'canonical_model',context.model.map(model_id))
    context['forecast_archive_sha256'] = context.model.str.split('/').str[0].map(
        {'D2':source_sha, 'D4':digest(D/'private/d4/forecasts.csv'),
         'XGB':digest(attribution.T/'xgboost/physics/predictions.csv')})
    context['rmse'] = context.canonical_model.map(scores.rmse)
    context['baseline_rmse'] = context.baseline.map(scores.rmse)
    separate = pd.DataFrame([dict(model=f'D2/{p}/M10', baseline='D1/MLP', **d2.loc[p,'M10'].to_dict(),
                                  forecast_archive_sha256=source_sha) for p in ('tuned','controlled')])
    return context, separate


def feature_mass(a):
    return abs(a).reshape(a.shape[0], -1, a.shape[-1]).sum(axis=1).mean(axis=0)


def rank_stats(frame):
    rows = []
    axes = [('fold',['reference'],'fold','ensemble'),
            ('reference',['fold'],'reference','ensemble'),
            ('seed',['reference','fold'],'member','seed')]
    for (model, unit), z in frame.groupby(['model','unit']):
        for dimension, keys, axis, member in axes:
            q = z[z.member.eq('ensemble') if member == 'ensemble' else ~z.member.eq('ensemble')]
            for identity, g in q.groupby(keys):
                if not isinstance(identity,tuple):
                    identity = (identity,)
                m = g.pivot(index=axis,columns='feature',values='mean_abs')
                for a,b in combinations(m.index,2):
                    rows.append(dict(model=model,unit=unit,dimension=dimension,
                                     **dict(zip(keys,identity)), first=str(a),second=str(b),
                                     rho=m.loc[a].rank().corr(m.loc[b].rank())))
    return pd.DataFrame(rows)


def review():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    numerical = read(ATTR/'numerics.csv').dropna(subset=['unit'])
    flagged = numerical[numerical.fine_flag.eq(True)]
    assert len(numerical) == 780 and len(flagged) == 13 and numerical.failed.eq(0).all()
    data, raw = load_matched_data(), read(DATA_FILE)
    splits = {f:(tr,sc) for f,tr,sc,_,_ in folds(data)}
    feature = read(ATTR/'feature.csv')
    feature = feature[feature.model.isin(flagged.model)].copy()
    original = feature.copy()
    details = []
    receipts = json.loads((attribution.PRIVATE/'verified_receipts.json').read_bytes())
    trusted = {(r['model'],r['fold']):r['private_checkpoint_sha256'] for r in receipts if 'fold' in r}
    for (model, f), group in flagged.groupby(['model','fold']):
        file = attribution.PRIVATE/(model.replace('/','_')+f'_fold{f}.pkl')
        assert digest(file) == trusted[model,f] == file.with_suffix('.sha256').read_text()
        saved = pickle.loads(file.read_bytes())
        changes = {k:a.copy() for k,a in saved['attrs'].items()}
        queue = iter(saved['checks'])
        remaining = set(zip(group.seed.astype(int),group.unit,group.reference))
        def targeted(fn,x,ref,absolute):
            r = next(queue)
            key = (r['seed'],r['unit'],r['reference'])
            if key in remaining:
                n = r['steps']
                a,b,c,d = [integrate(fn,x[:1],ref[:1],steps).numpy()[0] for steps in (n,2*n,2048,4096)]
                np.testing.assert_allclose(abs(b-a).max(),r['fine_delta'], atol=1e-11, rtol=1e-7)
                with torch.no_grad():
                    diff = (fn(x[:1])-fn(ref[:1])).item()
                seed,unit,ref_name = key
                aggregate_ref = 'mean' if ref_name=='mean' else 'training pair'
                changes[seed,unit,aggregate_ref][0] += (d-a)/(1 if ref_name=='mean' else 2)
                details.append(dict(model=model,fold=f,seed=seed,unit=unit,reference=ref_name,accepted_nodes=n,
                                    original_doubled_delta=abs(b-a).max(), original_4096_delta=abs(d-a).max(),
                                    delta_2048_4096=abs(d-c).max(),completeness_4096=abs(d.sum()-diff)))
                remaining.remove(key)
            return np.zeros(x.shape), {}
        tr, sc = splits[f]
        with patch.object(attribution,'checked',targeted):
            loaded = attribution.load_unit(model,f,tr,sc,raw)
        assert next(queue,None) is None and not remaining and loaded['hashes']==saved['hashes']
        cols = attribution.P['features'][model]
        for unit,ref in set((u,r) for _,u,r in changes):
            changes['ensemble',unit,ref] = np.mean([changes[s,unit,ref] for s in attribution.SEEDS],axis=0)
        for (member,unit,ref), a in changes.items():
            key = (feature.model.eq(model) & feature.fold.eq(f) & feature.member.eq(str(member)) &
                   feature.unit.eq(unit) & feature.reference.eq(ref))
            assert key.sum() == len(cols)
            feature.loc[key,'mean_abs'] = feature.loc[key,'feature'].map(dict(zip(cols,feature_mass(a),strict=True)))
    keys = ['model','fold','member','unit','reference']
    effect = feature[keys+['feature','family','mean_abs']].rename(columns={'mean_abs':'reviewed'})
    effect['archived'] = original.mean_abs
    effect['mass_change'] = abs(effect.reviewed-effect.archived)
    impact = []
    for key,g in effect.groupby(keys):
        lead = g.loc[g.archived.idxmax(),'feature']
        new = g.loc[g.reviewed.idxmax(),'feature']
        physics = g.family.ne('conventional')
        impact.append(dict(**dict(zip(keys,key)),leader_before=lead,leader_after=new,
                           max_feature_change_share=g.mass_change.max()/g.archived.sum(),
                           physics_share_before=g.loc[physics,'archived'].sum()/g.archived.sum(),
                           physics_share_after=g.loc[physics,'reviewed'].sum()/g.reviewed.sum()))
    impacts = pd.DataFrame(impact)
    rank_keys = ['model','unit','dimension','reference','fold','first','second']
    archived = rank_stats(original)
    updated = rank_stats(feature)
    ranks = archived.merge(updated,on=rank_keys,suffixes=('_before','_after'),validate='one_to_one')
    assert len(ranks)==len(archived)==len(updated)
    summary = ranks.groupby(['model','unit','dimension','reference'],dropna=False)[['rho_before','rho_after']].median().reset_index()
    return dict(ig_resolution=pd.DataFrame(details),ig_feature_impact=impacts,ig_rank_impact=summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=attribution.Path,default=AREA)
    args=parser.parse_args()
    start,cpu=time.perf_counter(),time.process_time()
    audit_inputs()
    context,m10=mapping()
    write_tables(args.output,dict(mapping=context,m10_resolution=m10,**review()))
    print(f'Targeted review wall {time.perf_counter()-start:.3f} s; CPU {time.process_time()-cpu:.3f} s; peak {peak_mib():.2f} MiB')


if __name__=='__main__':
    main()

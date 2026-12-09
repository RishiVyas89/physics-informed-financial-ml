"""Independent D6 aggregate checks and clean-output regeneration, without fitting."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parents[2]
AREA=ROOT/'results/tables/consolidated'
D=ROOT/'results/tables/deep_learning'
PARENT='fb1c48188e0e8d1056f93f70d9317404921ab114'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==PARENT
    manifest=D/'private/d5/reviewed_integration_inventory.csv'
    assert h(manifest)=='9ac3efeeea2bc9687ed3b7c4010243681b9b9c92cbeee0fcc54bd9ab4824efce'
    for r in csv.DictReader(manifest.open()):
        path=ROOT/r['path']
        assert path.stat().st_size==int(r['working_tree_bytes']) and h(path)==r['sha256']
    for env,record,key in [('.venv','original_environment','pip_freeze'),('.venv-dl','d0_manifest','installed')]:
        a=json.loads((D/f'{record}.json').read_bytes())
        assert subprocess.check_output([str(ROOT/env/'Scripts/python.exe'),'-m','pip','freeze','--all'],text=True).splitlines()==a[key]
        for path,sha in a.get('sha256',{}).items():assert h(ROOT/path)==sha
    assert h(ROOT/'data/processed/ml_dataset_v1_all_physics_dev.csv')=='7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29'
    get=lambda n:pd.read_csv(AREA/(n+'.csv'))
    models=get('model_registry').set_index('model_id')
    assert models.index.is_unique
    scores=get('master_scores')
    assert not scores.duplicated(['model_id','score_population','fold']).any()
    aligned=scores.query("score_population=='development-1008'")
    assert len(aligned)==5*71 and (aligned.groupby('model_id').n.sum()==2016).all()
    assert set(get('model_aliases').canonical)<=set(aligned.model_id)
    pooled=aligned.query('fold==0').set_index('model_id')
    for key,part in aligned.query('fold>0').groupby('model_id'):
        np.testing.assert_allclose([np.average(part.rmse**2,weights=part.n)**.5,np.average(part.mae,weights=part.n),np.average(part.qlike,weights=part.n)],
                                   pooled.loc[key,['rmse','mae','qlike']].astype(float),rtol=1e-10)
    aug=get('physics_augmentation_matrix')
    for r in aug.query("status=='evaluated'").itertuples():
        if r.family_policy.startswith('LSTM'):assert r.baseline=='D4/tuned/L1'
        if r.family_policy=='XGB/fixed':assert r.baseline=='XGB/fixed/X1'
        if r.family_policy=='XGB/tuned':assert r.baseline=='XGB/tuned/X1'
        for k in ('rmse','mae','qlike'):np.testing.assert_allclose(getattr(r,k+'_pct'),100*(pooled.loc[r.model_id,k]/pooled.loc[r.baseline,k]-1),atol=1e-10)
    assert aug.query("status=='not evaluated'").rmse_pct.isna().all()
    assert aug.query("family_policy=='LSTM/controlled' and status=='evaluated'").shape[0]==4
    special=pooled.loc['D4/controlled/L5'];assert round(special.qlike,2)==893101.95 and special.qlike_floor_count==special.negative_count==1
    families=get('statistical_evidence');boot=get('bootstrap_evidence')
    for name,n,s,b in [('XGB',228,0,171),('D1',36,0,27),('D2',108,42,81),('D3',48,0,36),('D4',48,0,36),('D5',48,5,36)]:
        v=families[families.family==name];assert len(v)==n and (v.adjusted_p<.05).sum()==s and (boot.family==name).sum()==b
        np.testing.assert_allclose(v.adjusted_p,multipletests(v.raw_p,method='holm')[1],atol=2e-12)
    w=get('computational_workload').query("phase in ['D1','D2','D3','D4','D5']")
    assert tuple(w.original_fits)==(340,3240,380,1780,240) and w.original_fits.sum()==5980 and w.targeted_refits.sum()==131
    boards=get('model_leaderboards')
    for (scope,m),part in boards.groupby(['scope','metric']):
        assert not part.model_id.duplicated().any()
        np.testing.assert_allclose(part.value,pooled.loc[part.model_id,m])
        np.testing.assert_array_equal(part['rank'],part.value.rank(method='min'))
    for path in AREA.glob('*.csv'):
        names=set(pd.read_csv(path,nrows=0).columns)
        assert not names&{'Date','session_position','actual','prediction','ensemble'}
        assert 'private/' not in path.read_text(encoding='utf8')
    evidence=json.loads((AREA/'d6a_reproducibility.json').read_bytes())
    for name,sha in evidence['aggregate_sha256'].items():assert h(ROOT/'results'/name)==sha
    with tempfile.TemporaryDirectory(prefix='d6-aggregate-') as folder:
        sub=Path(folder)
        subprocess.run([sys.executable,str(Path(__file__).with_name('consolidate_d6.py')),'--output-root',folder],
                       cwd=folder,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},check=True)
        for name,sha in evidence['aggregate_sha256'].items():assert h(sub/name)==sha,name
        assert h(sub/'tables/consolidated/d6a_reproducibility.json')==h(AREA/'d6a_reproducibility.json')
    print('PASS integrity, archive scores, alignment, aliases, denominators, multiplicity families, workload, rankings, privacy and isolated regeneration')


if __name__=='__main__':
    verify()

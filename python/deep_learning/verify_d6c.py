"""Check D6-C accounting, privacy and isolated deterministic regeneration."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from robustness_d6c import AREA, C, D, LOCAL, ROOT, SPEC, TARGET, comparisons, describe, digest, folds, load_inputs, load_matched_data, peak_mib, read
from report_d6c import FIG
from metrics import qlike_series

PRESERVED = (
    'engine_inspection.txt', 'methodology_inspection.txt', 'python/deep_learning/checkpoint_d4.py',
    'results/tables/deep_learning/d4_checkpoint_baseline.csv',
    'results/tables/deep_learning/d4_checkpoint_selected.csv',
    'results/tables/deep_learning/d4_checkpoint_status.json',
    'python/inspect_pe_inputs.py', 'results/preliminary_har_vs_naive.png',
    'results/preliminary_scores.csv',
)
# Four D4 files are the checkpoint utility and its three exports.
# The remaining five were present before D4 integration.


def check(out):
    registry, regime, extreme, _, _, _ = load_inputs(out)
    origins = registry.origins
    y = origins.actual.to_numpy()
    load = lambda name: read(out/(name+'.csv'))
    bias = load('bias').set_index('model')
    bins = load('calibration')
    assert len(bias)==71 and len(bins)==710
    assert (bins.groupby('model').n.sum()==1008).all()
    assert bins.n.value_counts().to_dict() == {101:568,100:142}
    assert (bias.under + bias.over + bias.equal == 1008).all()
    assert load('alignment').bitwise_target_match.all()
    assert (load('alignment').max_target_difference==0).all()
    assert describe(y,y,np.zeros(len(y),dtype=bool)) == {'n':0}
    np.testing.assert_allclose(qlike_series(np.array([.02,.02]),np.array([.01,.04])),
                              [4-np.log(4)-1,.25-np.log(.25)-1])
    by_fold = load('folds').set_index(['model','fold'])
    ratios = load('tradeoffs')
    concentration = load('error_concentration')
    for name, p in registry.forecasts.items():
        error = np.subtract(p,y)
        q = qlike_series(y,np.clip(p,SPEC['floor_volatility'],None))
        r = bias.loc[name]
        np.testing.assert_allclose([r.rmse,r.mae,r.qlike,r.mean_error,r.under_frequency],
                                   [np.linalg.norm(error)/np.sqrt(len(y)),np.linalg.norm(error,1)/len(y),
                                    np.mean(q),np.mean(error),np.count_nonzero(p<y)/len(y)], rtol=1e-10)
        z = bins[bins.model==name]
        np.testing.assert_allclose([np.average(z.mean_target,weights=z.n),np.average(z.mean_forecast,weights=z.n)],
                                   [y.mean(),p.mean()],rtol=1e-12)
        for col,x in [('se',error**2),('ae',abs(error)),('qlike',q)]:
            for row in concentration[(concentration.model==name)&(concentration.loss==col)].itertuples():
                np.testing.assert_allclose(row.loss_fraction,np.sort(x)[-row.n:].sum()/x.sum(),rtol=1e-10)
    for m,b in comparisons().items():
        a,r=by_fold.loc[m],by_fold.loc[b]
        for k in ('rmse','mae','qlike'):
            np.testing.assert_allclose(a[k+'_minus_baseline'],a[k]-r[k],rtol=1e-10,atol=1e-12)
    for row in ratios.query("dimension=='population'").itertuples():
        a,b=by_fold.loc[(row.model,0)],by_fold.loc[(row.baseline,0)]
        np.testing.assert_allclose([row.se_delta_per_all_origins,row.ae_delta_per_all_origins,row.qlike_delta_per_all_origins],
                                   [a.rmse**2-b.rmse**2,a.mae-b.mae,a.qlike-b.qlike],rtol=1e-10,atol=1e-12)
    score = load('regimes')
    for f,tr,sc,_,_ in folds(load_matched_data()):
        tr = tr.iloc[19:]
        lo,hi = np.percentile(tr.RV22_past.to_numpy(),[100/3,200/3])
        np.testing.assert_array_equal(regime[origins.fold.eq(f)],
                                      ['high' if x>hi else 'medium' if x>lo else 'low' for x in sc.RV22_past])
        np.testing.assert_array_equal(extreme[origins.fold.eq(f)],sc[TARGET]>=np.percentile(tr[TARGET],95))
    assert score.query("regime=='retrospective_extreme'").n.eq(140).all()
    for phase in (4,5):
        reference = read(D/f'd{phase}_regimes.csv').query("regime=='extreme'")
        for r in reference.itertuples():
            key=f'D4/{r.phase}/{r.group}' if phase==4 else 'D1/MLP' if r.group=='P0' else f'D5/{r.group}'
            row = score.query("model==@key and regime=='retrospective_extreme'").iloc[0]
            np.testing.assert_allclose(row[['rmse','mae','qlike']].astype(float),[r.rmse,r.mae,r.qlike],rtol=1e-10)
    hit=load('floor_failure').set_index('subset')
    assert hit.loc['official_all','qlike_floor_count']==1
    assert hit.loc['official_extreme','qlike_floor_count']==0
    assert round(hit.loc['official_all','qlike'],2)==893101.95
    assert len(load('mapping')) == len(load('ig_resolution')) == 13
    for path in out.glob('*.csv'):
        public = read(path)
        assert not set(public.columns)&{'Date','date','session_position','actual','prediction','target','forecast'}
        assert not re.search(r'\b\d{4}-\d{2}-\d{2}\b|[A-Za-z]:\\Users\\|private[/\\]', path.read_text())
    for path in [LOCAL/'run/dated_failures.csv', LOCAL/'run/archive_hashes.json', LOCAL/'inventory.csv']:
        subprocess.run(['git','check-ignore','-q',path.relative_to(ROOT).as_posix()],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    assert all((ROOT/p).is_file() for p in PRESERVED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-record', type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    check(AREA)
    results = {}
    with tempfile.TemporaryDirectory(prefix='d6c-aggregate-') as name:
        temp=Path(name)
        for script,extra in [('robustness_d6c.py',[]),('review_d6c.py',[]),('report_d6c.py',['--figures',str(temp/'figures')])]:
            result = subprocess.run([sys.executable,str(C/script),'--output',name,*extra],cwd=temp,
                                    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},check=True,capture_output=True,text=True)
            results[script] = result.stdout.strip()
        for path in AREA.glob('*.csv'):
            assert digest(temp/path.name)==digest(path),path.name
        for path in FIG.glob('*.pdf'):
            replay=temp/'figures'/path.name
            assert replay.read_bytes().startswith(b'%PDF-')
            results[path.name] = {'byte_identical':digest(replay)==digest(path)}
    results.update(validation_wall_seconds=time.perf_counter()-start, validation_peak_MiB=peak_mib())
    if args.runtime_record:
        args.runtime_record.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2))
    print('PASS historical integrity, archive alignment, scientific accounting, privacy and isolated regeneration')


if __name__=='__main__':
    main()

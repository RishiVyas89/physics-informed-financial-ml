"""Finalize public D6-B metadata and a private byte-level approval inventory."""
import ast
import csv
import json
import re
import subprocess
import time

from explain_d6b import C,D,OUT,P,PRIVATE,ROOT,SEEDS,T,digest
from report_d6b import FIG


def main():
    files=[]
    for label in P['features']:
        kind='native booster' if label.startswith('XGB') else 'NNLS solution' if label.endswith('/P2') else 'neural outer state'
        files.append(dict(model=label,artifact=kind,folds=4,seeds=1 if kind=='native booster' else 0 if kind=='NNLS solution' else 5,
            states=20 if kind=='neural outer state' else 4,status='verified',evidence='state digest, feature order and original-unit forecast reconstruction'))
    files.extend([dict(model='D2/M1; D5/P0',status='alias',artifact='D1/MLP',evidence='shared historical conventional MLP'),
        dict(model='development Ridge',status='unavailable',artifact='matched coefficient and scaling pairs',evidence='retained ablations only'),
        dict(model='XGB conventional and fixed controls',status='unavailable',artifact='fitted control boosters',evidence='no fresh attribution; no reconstruction by fitting')])
    with (OUT/'assets.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['model','artifact','folds','seeds','states','status','evidence']);w.writeheader();w.writerows(files)
    code=[C/k for k in ['d6b_protocol.json','d6b_gradients.py','explain_d6b.py','report_d6b.py','verify_d6b.py','finalize_d6b.py']]
    docs=[ROOT/'docs/d6b_methodology.md'];manifest=OUT/'reproducibility.json'
    members=code+docs+[f for f in OUT.iterdir() if f.is_file() and f!=manifest]+sorted(FIG.glob('*.pdf'))
    for f in members:
        if f.suffix=='.py':ast.parse(f.read_bytes())
        if f.suffix=='.md':
            for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',f.read_text(encoding='utf8')):
                assert (f.parent/link).is_file(),link
        if f.suffix=='.csv':
            with f.open() as stream:assert not set(next(csv.reader(stream)))&{'Date','session_position','actual','prediction','scoring_origin'}
    public={f.relative_to(ROOT).as_posix():digest(f) for f in sorted(members)}
    anchors={f'd{i} forecast archive':digest(D/f'private/d{i}/forecasts.csv') for i in (2,3,4,5)}
    anchors['tuned physics tree forecast archive']=digest(T/'xgboost/physics/predictions.csv')
    anchors['D6-A manifest']=digest(T/'consolidated/d6a_reproducibility.json')
    anchors['D3 context map']=digest(D/'private/d3/maps.npz')
    anchors['D4 context map']=digest(D/'private/d4/maps.npz')
    summary=json.loads((OUT/'runner.json').read_bytes())
    manifest.write_text(json.dumps(dict(parent=P['parent'],protocol_sha256=digest(C/'d6b_protocol.json'),
        dataset_sha256=P['dataset_sha256'],reference_sha256=anchors,public_sha256=public,
        inputs='Historical checksums where available; current serialized state fingerprints in asset_digests.csv',
        assets='36 boosters; 220 neural states; four NNLS solutions',reference_aliases=['D2 M1','D5 P0'],
        runner_elapsed_seconds=summary['end']-summary['start'],runner_cpu_seconds=summary['cpu'],runner_peak_MiB=summary['peak_MiB'],
        order=['d6b_gradients.py','explain_d6b.py','report_d6b.py','verify_d6b.py','finalize_d6b.py']),indent=2)+'\n')
    inventory=PRIVATE/'final_inventory.csv'
    with inventory.open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['path','working_tree_bytes','sha256'])
        for f in sorted(members+[manifest]):w.writerow([f.relative_to(ROOT).as_posix(),f.stat().st_size,digest(f)])
    assert not subprocess.check_output(['git','diff','HEAD','--name-only'])
    subprocess.run(['git','check-ignore','-q',inventory.relative_to(ROOT).as_posix()],check=True)
    print(len(members)+1,sum(f.stat().st_size for f in members+[manifest]),digest(inventory))
    print('Elapsed since freeze (min):',(time.time()-P['started'])/60)


if __name__=='__main__':main()

"""D6-C descriptive robustness of archived development forecasts."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from consolidate_d6 import A, C, D, ROOT, T, X, Registry, digest, folds, load_matched_data, read
from explain_d6b import integrity
from verify_development import DATA_FILE, TARGET
from benchmark_d3 import peak_mib

AREA = T / 'robustness'
CON = T / 'consolidated'
ATTR = T / 'attribution'
LOCAL = D / 'private/d6c'
PROTOCOL = C / 'd6c_protocol.json'
SPEC = json.loads(PROTOCOL.read_bytes())
METRICS = ['rmse', 'mae', 'qlike']
FLOOR = SPEC['floor_volatility']


def verify_inventory(path, sha):
    assert digest(path) == sha
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    for row in rows:
        file = ROOT / row['path']
        assert file.stat().st_size == int(row['working_tree_bytes'])
        assert digest(file) == row['sha256'], row['path']
    return rows


def audit_inputs():
    integrity()
    assert digest(PROTOCOL) == (AREA / 'protocol.sha256').read_text().split()[0]
    assert digest(DATA_FILE) == SPEC['development_sha256']
    manifest = D / 'private/d6b/final_inventory.csv'
    rows = verify_inventory(manifest, SPEC['d6b_inventory_sha256'])
    assert (len(rows), sum(int(r['working_tree_bytes']) for r in rows)) == (39, 3604618)
    paths = [T / 'physics_combined/physics_walk_forward_predictions.csv',
             T / 'diffusion_combined/diffusion_walk_forward_predictions.csv',
             T / 'pe_walk_forward_predictions.csv',
             *[X / f'xgb_{s}_predictions.csv' for s in ('fixed', 'tuned')],
             A / 'fixed_predictions.csv', A / 'predictions.csv',
             *[D / f'private/d1/fold{f}_forecasts.csv' for f in range(1, 5)],
             *[D / f'private/d{i}/forecasts.csv' for i in range(2, 6)]]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    for receipt in json.loads((D / 'private/d6b/verified_receipts.json').read_bytes()):
        label = receipt['model']
        if label.endswith('reference archive'):
            path = A / 'predictions.csv' if label.startswith('tuned tree') else D / f'private/{label[:2].lower()}/forecasts.csv'
            assert hashes[path.relative_to(ROOT).as_posix()] == receipt['sha256']
    for i in (3, 4):
        assert digest(D / f'private/d{i}/forecasts.csv') == json.loads((D / f'd{i}_reproducibility.json').read_bytes())['private_forecast_sha256']
    for name, sha in json.loads((D / 'd2_protocol.json').read_bytes())['reference_sha256'].items():
        assert digest(ROOT / name) == sha
    return hashes


class AlignmentRegistry(Registry):
    checks = None

    def add(self, key, phase, family, label, features, policy, archive, *args, **kwargs):
        z = archive.sort_values(['fold', 'Date']).reset_index(drop=True)
        assert {'Date', 'actual', 'fold'} <= set(z)
        assert not z.Date.duplicated().any()
        exact = np.array_equal(z.actual, self.origins.actual)
        if phase in ('Ridge', 'XGB'):
            assert exact
        max_error = np.max(abs(z.actual - self.origins.actual))
        assert max_error <= 5e-16
        self.checks.append(dict(model=key, source_phase=phase, count=len(z),
                                bitwise_target_match=exact, max_target_difference=max_error,
                                archive_session_positions='verified' if 'session_position' in z else 'resolved by exact date join'))
        super().add(key, phase, family, label, features, policy, archive, *args, **kwargs)


def load_inputs(work):
    registry = AlignmentRegistry(work)
    registry.checks = []
    registry.build()  # Deliberately omits the historical holdout loader.
    assert len(registry.forecasts) == 71 and set(SPEC['panel']) <= registry.forecasts.keys()
    origins = registry.origins
    raw = read(DATA_FILE)
    assert raw.shape == (2990, 28) and origins.Date.is_monotonic_increasing
    assert origins.actual.gt(0).all()
    reconstructed = np.sqrt(sum(raw.r.shift(-j)**2 for j in range(1, 6)))
    np.testing.assert_allclose(raw[TARGET].iloc[:-5], reconstructed.iloc[:-5], atol=5e-15, rtol=0)
    assert reconstructed.iloc[-5:].isna().all()
    zone, extreme, thresholds = [], [], []
    for f, train, score, _, _ in folds(load_matched_data()):
        train = train.iloc[19:]
        assert score.session_position.iloc[0] - train.session_position.iloc[-1] == 6
        lo, hi = train.RV22_past.quantile([1/3, 2/3])
        top = train[TARGET].quantile(.95)
        zone.extend(np.select([score.RV22_past <= lo, score.RV22_past <= hi], ['low', 'medium'], default='high'))
        extreme.extend(score[TARGET] >= top)
        thresholds.append(dict(fold=f, train_n=len(train), low_ceiling=lo, medium_ceiling=hi, retrospective_cutoff=top))
    for (phase, cols) in [(4, ['phase', 'group']), (5, ['group'])]:
        archive = read(D / f'private/d{phase}/forecasts.csv')
        for _, group in archive.groupby(cols):
            group = group.sort_values(['fold', 'Date'])
            np.testing.assert_array_equal(pd.to_datetime(group.Date), origins.Date)
            np.testing.assert_array_equal(group.extreme, extreme)
            if phase == 4:
                np.testing.assert_array_equal(group.regime, zone)
    assert sum(extreme) == 140
    pos = origins.session_position.to_numpy()
    observable = raw.RV5_past.diff().to_numpy()[pos]
    retrospective = origins.actual.to_numpy() - origins.RV5_past.to_numpy()
    assert np.isfinite(observable).all()
    return registry, np.array(zone), np.array(extreme), thresholds, observable, retrospective


def losses(y, p):
    e = p - y
    ratio = (y / np.maximum(p, FLOOR))**2
    return e, pd.DataFrame(dict(se=e**2, ae=abs(e), qlike=ratio - np.log(ratio) - 1,
                                variance_ratio=ratio))


def describe(y, p, mask):
    y, p = y[mask], p[mask]
    if not len(y):
        return dict(n=0)
    e, loss = losses(y, p)
    return dict(n=len(y), rmse=np.sqrt(loss.se.mean()), mae=loss.ae.mean(), qlike=loss.qlike.mean(),
                mean_error=e.mean(), median_error=np.median(e), mean_forecast=p.mean(),
                mean_target=y.mean(), mean_ratio=p.mean()/y.mean(), median_origin_ratio=np.median(p/y),
                origin_ratio_p05=np.quantile(p/y, .05), under=np.sum(e < 0), over=np.sum(e > 0),
                equal=np.sum(e == 0), under_frequency=np.mean(e < 0), over_frequency=np.mean(e > 0),
                severe_under=np.sum(p < .5*y), qlike_floor_count=np.sum(p < FLOOR),
                raw_negative_count=np.sum(p < 0), p95_absolute=np.quantile(abs(e), .95),
                p99_under_magnitude=np.quantile(np.maximum(-e, 0), .99), max_absolute=abs(e).max())


def comparisons():
    matrix = read(CON / 'physics_augmentation_matrix.csv').query("status=='evaluated'")
    base = dict(zip(matrix.model_id, matrix.baseline, strict=True))
    base.update({'D3/Flat': 'D3/LSTM', **{f'D5/P{i}': 'D5/P1' for i in (2, 3, 4, 5)}})
    return base


def flags(e, y, p):
    return {'severe_under': p < .5*y, 'other_under': (e < 0) & (p >= .5*y),
            'over': e > 0, 'equal': e == 0}


def generate(out, private=None):
    reg, zone, extreme, thresholds, observable, retrospective = load_inputs(out)
    y = reg.origins.actual.to_numpy()
    fold = reg.origins.fold.to_numpy()
    pos = reg.origins.session_position.to_numpy()
    all_rows = np.ones(len(y), bool)
    models = reg.forecasts
    panel = SPEC['panel']
    baseline = comparisons()
    rows = {name: [] for name in ('folds', 'regimes', 'bias', 'calibration', 'error_concentration',
                                  'failure_direction', 'tradeoffs', 'floor_failure')}
    archived = read(CON / 'master_scores.csv').query("score_population=='development-1008'").set_index(['model_id', 'fold'])
    regimes = {'low': zone == 'low', 'medium': zone == 'medium', 'high': zone == 'high',
               'retrospective_extreme': extreme}
    for name, p in models.items():
        e, loss = losses(y, p)
        for f in range(5):
            mask = fold == f if f else all_rows
            score = describe(y, p, mask)
            r = archived.loc[name, f]
            np.testing.assert_allclose([score[k] for k in METRICS], r[METRICS].astype(float), rtol=1e-10, atol=2e-14)
            assert score['qlike_floor_count'] == r.qlike_floor_count
            rows['folds'].append(dict(model=name, fold=f, **score))
        rows['bias'].append(dict(model=name, **describe(y, p, all_rows)))
        for regime, mask in regimes.items():
            rows['regimes'].append(dict(model=name, regime=regime, **describe(y, p, mask)))
        for b, ids in enumerate(np.array_split(np.argsort(p, kind='stable'), 10), 1):
            rows['calibration'].append(dict(model=name, bin=b, n=len(ids), mean_forecast=p[ids].mean(),
                                            mean_target=y[ids].mean()))
        for col in ('ae', 'se', 'qlike'):
            v = loss[col].to_numpy()
            order = np.argsort(-v, kind='stable')
            for pct in (1, 5, 10):
                ids = order[:math.ceil(len(p)*pct/100)]
                ix = np.sort(ids)
                lengths = np.diff(np.r_[0, np.flatnonzero((np.diff(pos[ix]) != 1) |
                                                          (np.diff(fold[ix]) != 0))+1, len(ix)])
                rows['error_concentration'].append(dict(model=name, loss=col, worst_pct=pct, n=len(ids),
                    loss_fraction=v[ids].sum()/v.sum(), maximum=v[ids[0]], extreme_count=extreme[ids].sum(),
                    clusters=len(lengths), longest_cluster=lengths.max()))
                if private is not None and name in panel and pct == 5:
                    block = reg.origins.iloc[ids][['Date', 'fold', 'session_position', 'actual']].copy()
                    block['forecast'], block['loss'] = p[ids], v[ids]
                    block.assign(model=name, loss_type=col).to_csv(private/'dated_failures.csv', mode='a',
                        header=not (private/'dated_failures.csv').exists(), index=False)
        for measure, change in [('observable_RV5_change', observable), ('retrospective_future_vs_past', retrospective)]:
            for direction, mask in [('rising', change > 0), ('falling', change < 0), ('flat', change == 0)]:
                rows['failure_direction'].append(dict(model=name, measure=measure, direction=direction,
                                                      **(describe(y, p, mask) if mask.sum() >= 5 else {'n': mask.sum()})))

    pairs = [(m, baseline[m]) for m in panel if m in baseline]
    pairs += [('D5/P2', 'D5/P5'), ('D5/P4', 'D5/P3'), ('D4/controlled/L5', 'D4/tuned/L1')]
    for name, ref in dict.fromkeys(pairs):
        p, b = models[name], models[ref]
        e, loss = losses(y, p)
        _, base_loss = losses(y, b)
        delta = loss[['se', 'ae', 'qlike']] - base_loss[['se', 'ae', 'qlike']]
        strata = {'population': {'all': all_rows}, 'observable': {k:v for k,v in regimes.items() if k != 'retrospective_extreme'},
                  'retrospective': {'extreme': extreme, 'other': ~extreme},
                  'forecast_error': flags(e, y, p), 'floor': {'hit': p < FLOOR, 'no_hit': p >= FLOOR}}
        for dimension, masks in strata.items():
            np.testing.assert_array_equal(np.sum(list(masks.values()), axis=0), 1)
            np.testing.assert_allclose(sum(delta.loc[m].sum().to_numpy() for m in masks.values()),
                                       delta.sum().to_numpy(), rtol=1e-11, atol=1e-13)
            for label, m in masks.items():
                row = dict(model=name, baseline=ref, dimension=dimension, subset=label, n=m.sum())
                for col in ('se', 'ae', 'qlike'):
                    row[col+'_delta_per_all_origins'] = delta.loc[m, col].sum()/len(p)
                    row[col+'_delta_within_subset'] = delta.loc[m, col].mean()
                row.update(mean_variance_ratio=loss.loc[m, 'variance_ratio'].mean(),
                           baseline_mean_variance_ratio=base_loss.loc[m, 'variance_ratio'].mean(),
                           qlike_loss_share=loss.loc[m,'qlike'].sum()/loss.qlike.sum(),
                           squared_error_share=loss.loc[m,'se'].sum()/loss.se.sum())
                if m.sum() < 5:
                    row = {k: row[k] for k in ('model', 'baseline', 'dimension', 'subset', 'n')}
                rows['tradeoffs'].append(row)
        if name == 'D4/controlled/L5':
            hit = p < FLOOR
            assert hit.sum() == 1 and (hit & extreme).sum() == 0
            for label, mask in [('official_all', all_rows), ('official_extreme', extreme),
                                ('retrospective_excluding_floor_hit', ~hit)]:
                rows['floor_failure'].append(dict(model=name, subset=label,
                                                  **describe(y, p, mask)))

    tables = {k: pd.DataFrame(v) for k,v in rows.items()}
    for label, keys in [('folds', ['fold']), ('regimes', ['regime'])]:
        df = tables[label]
        for metric in METRICS:
            df[metric+'_rank'] = df.groupby(keys)[metric].rank(method='min')
            index = df.set_index(['model', *keys])[metric]
            df[metric+'_minus_baseline'] = [
                row[metric] - index.loc[(baseline[row.model], *(row[k] for k in keys))]
                if row.model in baseline else np.nan for _,row in df.iterrows()]
        df['baseline'] = df.model.map(baseline)
    folds_df = tables['folds'].query('fold>0')
    stability = []
    for name, block in folds_df.groupby('model'):
        r = dict(model=name, baseline=baseline.get(name, ''))
        for metric in METRICS:
            ranks = block[metric+'_rank']
            diff = block[metric+'_minus_baseline']
            r.update({metric+'_rank_min':ranks.min(), metric+'_rank_max':ranks.max(),
                      metric+'_fold_arithmetic_mean':block[metric].mean(),
                      metric+'_folds_better':int((diff<0).sum()) if diff.notna().any() else np.nan})
        stability.append(r)
    tables.update(fold_stability=pd.DataFrame(stability), alignment=pd.DataFrame(reg.checks),
                  regime_thresholds=pd.DataFrame(thresholds))
    return tables


def write_tables(out, tables):
    for name, frame in sorted(tables.items()):
        frame.to_csv(out / (name+'.csv'), index=False, lineterminator='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=AREA)
    parser.add_argument('--private', type=Path)
    args = parser.parse_args()
    started, cpu = time.perf_counter(), time.process_time()
    hashes = audit_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.private:
        args.private.mkdir(parents=True, exist_ok=True)
        if (args.private/'dated_failures.csv').exists():
            raise FileExistsError('Use an empty private output location')
        (args.private/'archive_hashes.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    write_tables(args.output, generate(args.output, args.private))
    print(f'Analysis wall {time.perf_counter()-started:.3f} s; CPU {time.process_time()-cpu:.3f} s; peak {peak_mib():.2f} MiB')


if __name__ == '__main__':
    main()

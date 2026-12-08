"""RF/GBDT using the saved paper splits, fixed parameters and original H45."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import warnings
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(Path(__file__).with_name('blind_config.json').read_text())
MODES = CONFIG['modes']

def metrics(y, prediction):
    yc, pc = y-y.mean(), prediction-prediction.mean()
    defined = (np.ptp(y) > 1e-12*max(1., np.max(abs(y)))
               and np.ptp(prediction) > 1e-12*max(1., np.max(abs(prediction))))
    return dict(pcc=float(yc@pc/np.sqrt((yc@yc)*(pc@pc))) if defined else None,
                mae=float(np.mean(abs(prediction-y))),
                rmse=float(np.sqrt(np.mean((prediction-y)**2))))

def fit_fold(job):
    split, estimator, mode, output = job
    def load(ids):
        xs, ys = [], []
        for pid in ids:
            with np.load(ROOT/'features/blind'/f'{pid}.npz', allow_pickle=False) as d:
                xs.append(np.column_stack([d[key] for key in MODES[mode]]))
                ys.append(d['y'].copy())
        return np.concatenate(xs), ys
    x, y = load(split['train'])
    xt, targets = load(split['test'])
    model_class = RandomForestRegressor if estimator == 'RF' else GradientBoostingRegressor
    model = model_class(**CONFIG['estimators'][estimator])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x, np.concatenate(y))
        pred = model.predict(xt)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite predictions')
    offset, arrays, rows = 0, {}, []
    for pid, target in zip(split['test'], targets):
        pp = pred[offset:offset+len(target)]; offset += len(target)
        rows.append(dict(protein_id=pid, fold=split['fold'], n_residues=len(target), **metrics(target, pp)))
        arrays[pid+'_y'] = target; arrays[pid+'_prediction'] = pp
        with np.load(ROOT/'features/blind'/f'{pid}.npz') as d:
            arrays[pid+'_target_index'] = d['target_index']
    path = Path(output)/f"fold_{split['fold']:03d}.npz"
    np.savez_compressed(path, **arrays)
    path.with_suffix('.json').write_text(json.dumps(dict(split=split, warnings=[str(w.message) for w in caught],
        prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2)+'\n')
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['347','Small','Medium','Large'], default='347')
    parser.add_argument('--model', choices=['RF','GBDT'], default='RF')
    parser.add_argument('--mode', choices=list(MODES), default='H45_A12')
    parser.add_argument('--scheme', choices=['LOPO','10fold'], default='10fold')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--fold', type=int, help='Only one saved fold; a partial run, not the full dataset score')
    parser.add_argument('--output', type=Path, required=True, help='New directory only')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    split_path = ROOT/'datasets/rosters/blind/blind_splits.json'
    all_splits = json.loads(split_path.read_text())
    full = [s for s in all_splits if s['group']==args.dataset and s['scheme']==args.scheme]
    selected = full if args.fold is None else [s for s in full if s['fold']==args.fold]
    if not selected:
        parser.error('No matching fold')
    expected = sorted(pid for s in full for pid in s['test'])
    roster_name = 'all_347.csv' if args.dataset == '347' else f'{args.dataset.lower()}.csv'
    with (ROOT/'datasets/rosters/blind'/roster_name).open(encoding='utf-8-sig') as handle:
        roster = [row['PDB_ID'] for row in csv.DictReader(handle)]
    if len(roster) != len(set(roster)) or sorted(roster) != expected:
        parser.error('Saved cross-validation splits do not match the selected blind roster')
    assert len(expected) == len(set(expected))
    for s in full:
        assert not set(s['train']) & set(s['test'])
        assert set(s['train']) | set(s['test']) == set(expected)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(dataset=args.dataset, model=args.model, mode=args.mode, scheme=args.scheme,
                    fold=args.fold, parameters=CONFIG['estimators'][args.model],
                    preprocessing=CONFIG['preprocessing'], planned_folds=len(selected),
                    input_sha256={pid:hashlib.sha256((ROOT/'features/blind'/f'{pid}.npz').read_bytes()).hexdigest()
                                  for pid in expected},
                    split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    environment=dict(python=platform.python_version(), numpy=np.__version__,
                                     scipy=scipy.__version__, sklearn=sklearn.__version__))
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    jobs = [(s, args.model, args.mode, str(args.output)) for s in selected]
    rows = []
    if args.workers == 1:
        for job in jobs:
            rows.extend(fit_fold(job)); print('Completed fold',job[0]['fold'],flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            for result in pool.map(fit_fold, jobs):
                rows.extend(result); print('Completed proteins',len(rows),flush=True)
    complete = sorted(r['protein_id'] for r in rows) == expected
    valid = [r['pcc'] for r in rows if r['pcc'] is not None]
    summary = dict(status='complete' if complete else 'partial', proteins=len(rows),
                   valid_pcc=len(valid), mean_pcc=float(np.mean(valid)) if complete and valid else None,
                   mean_mae=float(np.mean([r['mae'] for r in rows])) if complete else None,
                   mean_rmse=float(np.mean([r['rmse'] for r in rows])) if complete else None)
    with (args.output/'per_protein_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

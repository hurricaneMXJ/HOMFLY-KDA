"""Within-protein Lasso using the paper's zero-observed-crossing encoding."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import scipy
import sklearn
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso,LassoLars
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import pearsonr
def fit(X,y,penalty):
    assert penalty > 0
    scaler=StandardScaler();Xs=scaler.fit_transform(X);solver='coordinate_descent';logs=[]
    for limit in (100000,1000000):
        model=Lasso(alpha=penalty,max_iter=limit,tol=1e-8,selection='cyclic',fit_intercept=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(Xs,y)
        logs.extend(str(w.message) for w in caught)
        if not any(issubclass(w.category,ConvergenceWarning) for w in caught):break
    else:
        solver='lasso_lars_same_objective';model=LassoLars(alpha=penalty,max_iter=10000,fit_intercept=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(Xs,y)
        logs.extend(str(w.message) for w in caught)
        assert not caught,logs
    pred=model.predict(Xs);assert np.isfinite(pred).all()
    error=pred-y;n=len(y);active=model.coef_!=0;gradient=Xs.T@error/n
    kkt=float(max(abs(error.mean()),np.max(np.where(active,abs(gradient+penalty*np.sign(model.coef_)),np.maximum(abs(gradient)-penalty,0)))))
    assert kkt<1e-5*max(1,float(np.std(y))),kkt
    centered=Xs-Xs.mean(axis=0);yc=y-y.mean();resid=yc-centered@model.coef_
    theta=resid/(n*max(1,float(np.max(abs(centered.T@resid)))/(n*penalty)))
    primal=float(resid@resid/(2*n)+penalty*np.sum(abs(model.coef_)))
    gap=primal-float(yc@theta-n*(theta@theta)/2)
    assert -1e-10*max(1,primal)<=gap<1e-7*max(1,float(np.var(y))),gap
    reason='constant_target' if np.ptp(y)==0 else 'constant_prediction' if np.ptp(pred)==0 else 'defined'
    pcc=float(pearsonr(y,pred).statistic) if reason=='defined' else None
    if pcc is not None:assert abs(pcc-float(np.corrcoef(y,pred)[0,1]))<1e-12
    metric=dict(pcc=pcc,pcc_status=reason,mae=float(np.mean(abs(error))),rmse=float(np.sqrt(np.mean(error**2))),
                nonzero_coefficients=int(active.sum()),iterations=int(model.n_iter_),kkt=kkt,primal_dual_gap=gap,
                constant_columns=int(np.sum(np.ptp(X,axis=0)==0)),solver=solver,warnings='; '.join(logs))
    return metric,dict(prediction=pred,coefficients=model.coef_,intercept=model.intercept_,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['All364', 'Small', 'Medium', 'Large'], default='All364')
    parser.add_argument('--protein', help='Optional single protein from the selected dataset')
    parser.add_argument('--features', type=Path, default=ROOT/'features/within_protein',
                        help='Folder of bundled or regenerated per-protein NPZ inputs')
    parser.add_argument('--output', type=Path, required=True, help='New directory only')
    args = parser.parse_args()
    name = 'all_364.csv' if args.dataset == 'All364' else f'{args.dataset.lower()}.csv'
    with (ROOT/'datasets/rosters/lasso'/name).open(encoding='utf-8-sig') as f:
        ids = sorted(r['PDB_ID'].upper() for r in csv.DictReader(f))
    if args.protein:
        pid = args.protein.upper()
        if pid not in ids:
            parser.error('Protein does not belong to the selected dataset')
        ids = [pid]
    args.output.mkdir(parents=True, exist_ok=False)
    rows, fingerprints = [], {}
    for pid in ids:
        path = args.features/f'{pid}.npz'
        fingerprints[pid] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as d:
            x = d['H45'].copy()
            x[d['crossing_counts'] == 0] = 10000.0
            np.testing.assert_array_equal(x, d['Z45'])
            metric, arrays = fit(x, d['y'], 0.16)
            np.savez_compressed(args.output/f'{pid}.npz', y=d['y'],
                                target_index=d['target_index'], geometry_index=d['geometry_index'], **arrays)
            rows.append(dict(protein_id=pid, n_residues=len(d['y']), **metric))
        print(pid, metric['pcc'], flush=True)
    with (args.output/'per_protein_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    valid = [r['pcc'] for r in rows if r['pcc'] is not None]
    summary = dict(dataset=args.dataset, selected_protein=args.protein,
                   proteins=len(rows), valid_pcc=len(valid),
                   mean_pcc=float(np.mean(valid)) if valid else None,
                   mean_mae=float(np.mean([r['mae'] for r in rows])),
                   mean_rmse=float(np.mean([r['rmse'] for r in rows])),
                   undefined_pcc=[r['protein_id'] for r in rows if r['pcc'] is None])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    protocol = dict(lambda_value=0.16, feature='H45 with zero-observed-crossing cells set to 10000',
                    preprocessing='Per-protein StandardScaler; unscaled target; unpenalized intercept',
                    evaluation='Within-protein in-sample fitting', input_sha256=fingerprints,
                    code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__)]},
                    environment=dict(python=platform.python_version(), numpy=np.__version__,
                                     scipy=scipy.__version__, sklearn=sklearn.__version__))
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

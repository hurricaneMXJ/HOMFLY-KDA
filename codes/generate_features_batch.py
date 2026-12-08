"""Bounded, protein-parallel feature batch with per-protein durable caches."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import feature_generation as r


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def calculate_protein(package, out, protein, policy, expected_base, deadline, target_limit, scale_limit):
    out = Path(out)
    targets = r.read_csv(Path(package) / 'features/processed/targets' / (protein + '.csv'))
    n = min(len(targets), target_limit) if target_limit else len(targets)
    scales = min(policy['scale_count'], scale_limit) if scale_limit else policy['scale_count']
    progress_path = out / 'progress' / (protein + '.json')
    progress = dict(protein=protein, pid=os.getpid(), status='running', completed=0,
                    failed=0, expected=n * scales, full_target_count=len(targets),
                    started=utc_now(), updated=utc_now())
    matrix = [[None] * scales for _ in range(n)]
    computed = 0
    stopped = False
    event_path = out / 'events' / (protein + '.jsonl')
    try:
        atomic_json(progress_path, progress)
        with event_path.open('a', encoding='utf-8') as events:
            for ti in range(n):
                for si in range(scales):
                    if time.monotonic() >= deadline or (out / 'STOP').exists():
                        stopped = True
                        break
                    task = r.load_task(package, protein, ti, si, policy)
                    if task['base'] != expected_base:
                        raise r.CacheMismatch('Inputs, code or environment differ from the frozen run manifest')
                    state = r.run_task(task, out / 'cache')
                    computed += state['computed_this_invocation']
                    if state['status'] == 'complete':
                        matrix[ti][si] = state['result']['feature_float']
                        progress['completed'] += 1
                    else:
                        progress['failed'] += 1
                    events.write(json.dumps(dict(time=utc_now(), target_index=ti, scale_index=si,
                        status=state['status'], cache_hit=state['cache_hit'],
                        computed=state['computed_this_invocation'],
                        last_event=state['events'][-1] if state['events'] else None)) + '\n')
                    events.flush()
                    if (progress['completed'] + progress['failed']) % 10 == 0:
                        progress.update(updated=utc_now(), computed_projections=computed)
                        atomic_json(progress_path, progress)
                if stopped:
                    break
        progress['status'] = 'paused' if stopped else ('incomplete' if progress['failed'] else 'complete')
        # A matrix is released only when every required cell is complete.
        if progress['status'] == 'complete':
            dest = out / 'features' / (protein + '.csv')
            temp = dest.with_suffix('.csv.tmp')
            identity = ['target_index', 'geometry_index', 'protein_id', 'model_ordinal',
                        'ter_segment', 'chain', 'res_seq', 'insertion_code', 'res_name', 'altloc']
            with temp.open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(identity + [f'H{si + 1:02d}' for si in range(scales)])
                for ti, values in enumerate(matrix):
                    writer.writerow([targets[ti][key] for key in identity] + values)
            os.replace(temp, dest)
            progress['feature_sha256'] = r.digest(dest.read_bytes())
            progress['feature_rows'] = n
            progress['feature_columns'] = scales
        progress.update(updated=utc_now(), computed_projections=computed)
    except Exception as exc:
        progress.update(status='error', error=f'{type(exc).__name__}: {exc}', updated=utc_now())
    atomic_json(progress_path, progress)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-package', type=Path, required=True)
    parser.add_argument('--roster', type=Path, required=True, help='CSV with a PDB_ID column, or a JSON list of PDB IDs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--hours', type=float, default=9 + 40 / 60)
    parser.add_argument('--target-limit', type=int, help='Smoke check only')
    parser.add_argument('--scale-limit', type=int, help='Smoke check only')
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.hours <= 24:
        parser.error('Require positive workers and hours <= 24')
    if any(x is not None and x < 1 for x in (args.target_limit, args.scale_limit)):
        parser.error('Limits must be positive')
    package = args.data_package.resolve()
    out = args.output.resolve()
    if args.roster.suffix.lower() == '.csv':
        with args.roster.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or 'PDB_ID' not in reader.fieldnames:
                parser.error('Roster CSV must contain a PDB_ID column')
            proteins = [row['PDB_ID'].strip().upper() for row in reader]
    else:
        proteins = json.loads(args.roster.read_text())
    if (not isinstance(proteins, list) or not proteins
            or any(not isinstance(pid, str) or len(pid) != 4 or not pid.isalnum() for pid in proteins)
            or len(proteins) != len(set(proteins))):
        parser.error('Roster must be a nonempty list of unique protein IDs')
    policy = r.load_policy()
    manifest = dict(schema=1, proteins=proteins, policy=policy,
        batch_sha256=r.digest(Path(__file__).read_bytes()),
        target_limit=args.target_limit, scale_limit=args.scale_limit,
        interpretation='Fixed-source-order descriptor; no assertion of arbitrary-order invariance or global convergence',
        bases={pid:r.load_task(package, pid, 0, 0, policy)['base'] for pid in proteins})
    out.mkdir(parents=True, exist_ok=True)
    # Prevent two schedulers from sharing the same run directory.
    import fcntl
    with (out / 'batch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = out / 'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise r.CacheMismatch('Batch manifest changed; use a new output directory')
        else:
            atomic_json(manifest_path, manifest)
        if (out / 'STOP').exists():
            raise RuntimeError('STOP exists; rename it before resuming')
        for folder in ('cache', 'progress', 'events', 'features'):
            (out / folder).mkdir(exist_ok=True)
        started = utc_now()
        deadline = time.monotonic() + args.hours * 3600
        monitor = dict(status='running', pid=os.getpid(), started=started, workers=args.workers,
            time_budget_hours=args.hours, protein_count=len(proteins),
            stop_rule='Stop between cells after budget/STOP; current cell may take up to 600s plus I/O',
            completed_proteins=0, results=[])
        atomic_json(out / 'status.json', monitor)
        print(json.dumps(dict(event='started', pid=os.getpid(), proteins=len(proteins),
                              workers=args.workers, output=str(out))), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = [executor.submit(calculate_protein, str(package), str(out), pid, policy,
                       manifest['bases'][pid], deadline, args.target_limit, args.scale_limit) for pid in proteins]
            try:
                for future in as_completed(futures):
                    result = future.result()
                    monitor['results'].append(result)
                    monitor['completed_proteins'] += result['status'] == 'complete'
                    monitor['updated'] = utc_now()
                    atomic_json(out / 'status.json', monitor)
                    print(json.dumps(dict(event='protein_finished', **result)), flush=True)
            except BaseException:
                (out / 'STOP').touch()
                monitor.update(status='interrupted', updated=utc_now())
                atomic_json(out / 'status.json', monitor)
                raise
        monitor.update(status='complete' if monitor['completed_proteins'] == len(proteins) else 'stopped_with_pending',
                       finished=utc_now())
        atomic_json(out / 'status.json', monitor)
        return 0 if monitor['status'] == 'complete' else 2


if __name__ == '__main__':
    sys.exit(main())

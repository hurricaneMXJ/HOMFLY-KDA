"""Prepare PDB data, generate HOMFLY features, and export H45/Z45 inputs."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import prepare_data

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


@contextmanager
def exclusive_lock(path):
    import fcntl
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process is using {path}') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def prepare():
    # Serialize preparation across runs without adding files to the release.
    key = hashlib.sha256(str(ROOT).encode()).hexdigest()
    lock = Path(tempfile.gettempdir()) / f'homfly-prepare-{key}.lock'
    with exclusive_lock(lock):
        dest = ROOT/'features/processed'
        if dest.exists():
            prepare_data.verify(ROOT, False)
        else:
            with tempfile.TemporaryDirectory(prefix='.prepare-', dir=ROOT/'features') as temp:
                built = Path(temp)/'processed'
                prepare_data.build(ROOT, built)
                built.rename(dest)
            print('Prepared protein coordinates and targets.', flush=True)


def run_script(name, *arguments):
    return subprocess.run(
        [sys.executable, '-B', str(ROOT/'codes'/name), *map(str, arguments)],
        cwd=ROOT, check=False).returncode


def export_completed(out, state, results):
    folder = out/'npz'
    folder.mkdir(exist_ok=True)
    for result in results:
        if result['status'] != 'complete':
            continue
        pid = result['protein']
        dest = folder/f'{pid}.npz'
        if dest.exists():
            if state['exports'].get(pid) != prepare_data.sha(dest):
                raise ValueError(f'Existing export changed or is untracked: {dest}')
            continue
        temp = folder/f'.{pid}.npz.tmp'
        # A failed export only leaves a temporary file owned by this workflow.
        temp.unlink(missing_ok=True)
        code = run_script('export_features.py', '--cache-dir', out/'run/cache',
                          '--protein', pid, '--output', temp)
        if code:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f'Export failed for {pid} (exit {code})')
        # Record the hash first so an interruption after rename remains resumable.
        state['exports'][pid] = prepare_data.sha(temp)
        save_json(out/'workflow.json', state)
        temp.replace(dest)


def workflow(args, proteins, out):
    manifest = out/'workflow.json'
    code_files = sorted((ROOT/'codes').rglob('*.py'))
    config_files = sorted((ROOT/'codes').rglob('*.json'))
    identity = dict(proteins=proteins,
        input_manifest_sha256=prepare_data.sha(ROOT/'codes/data_config/input_manifest.csv'),
        code_sha256={str(p.relative_to(ROOT)):prepare_data.sha(p)
                     for p in code_files + config_files})
    if manifest.exists():
        state = json.loads(manifest.read_text())
        if state['identity'] != identity:
            raise ValueError('Inputs, code or protein selection changed; choose a new --output directory')
    else:
        other = [p for p in out.iterdir() if p.name != '.workflow.lock']
        if other:
            raise ValueError('Output directory is not an existing feature workflow; choose a new --output')
        state = dict(identity=identity, exports={}, status='running')
        save_json(manifest, state)
    roster = out/'roster.csv'
    expected = 'PDB_ID\n' + ''.join(pid+'\n' for pid in proteins)
    if roster.exists() and roster.read_text() != expected:
        raise ValueError('Saved workflow roster changed')
    if not roster.exists():
        roster.write_text(expected)
    prepare()
    previous_completed = -1
    while True:
        if (out/'run/STOP').exists():
            print(f'Run stopped. Remove {out / "run/STOP"} when ready to resume.', flush=True)
            return 2
        code = run_script('generate_features_batch.py', '--data-package', ROOT,
                          '--roster', roster, '--output', out/'run',
                          '--workers', args.workers, '--hours', args.hours)
        if code not in (0, 2):
            raise RuntimeError(f'Feature generation failed (exit {code})')
        status = json.loads((out/'run/status.json').read_text())
        results = status['results']
        if len(results) != len(proteins) or {r['protein'] for r in results} != set(proteins):
            raise ValueError('Batch did not return the selected proteins')
        export_completed(out, state, results)
        if code == 0 and all(r['status'] == 'complete' for r in results):
            state['status'] = 'complete'
            save_json(manifest, state)
            print(f'Complete: {len(proteins)} protein NPZ files in {out / "npz"}', flush=True)
            return 0
        state['status'] = 'pending'
        save_json(manifest, state)
        completed = sum(r['completed'] for r in results)
        if (any(r['status'] in ('error', 'incomplete') or r['failed'] for r in results)
                or completed <= previous_completed):
            print(f'Unfinished cells require attention; inspect {out / "run/status.json"}. '
                  'Completed proteins have been exported.', flush=True)
            return 2
        previous_completed = completed
        print('Time limit reached; continuing from saved progress.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['All364', 'Small', 'Medium', 'Large'], default='All364')
    parser.add_argument('--protein', help='Generate only this protein from the selected dataset')
    parser.add_argument('--output', type=Path, help='Run directory; default: ../homfly_generated/<dataset>')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--hours', type=float, default=9 + 40 / 60,
                        help='Time per batch pass (0 < hours <= 24); paused passes continue automatically')
    args = parser.parse_args(argv)
    if args.workers < 1 or not 0 < args.hours <= 24:
        parser.error('Require positive workers and 0 < hours <= 24')
    if sys.platform == 'win32':
        parser.error('The current feature backend requires macOS or Linux; use WSL on Windows')
    name = 'all_364.csv' if args.dataset == 'All364' else args.dataset.lower()+'.csv'
    with (ROOT/'datasets/rosters/lasso'/name).open(encoding='utf-8-sig') as handle:
        proteins = [r['PDB_ID'] for r in csv.DictReader(handle)]
    if args.protein:
        pid = args.protein.upper()
        if pid not in proteins:
            parser.error('Protein does not belong to the selected dataset')
        proteins = [pid]
    suffix = args.protein.upper() if args.protein else args.dataset.lower()
    out = (args.output or ROOT.parent/'homfly_generated'/suffix).resolve()
    if out == ROOT or ROOT in out.parents:
        parser.error('Choose an output directory outside the release package')
    out.mkdir(parents=True, exist_ok=True)
    try:
        with exclusive_lock(out/'.workflow.lock'):
            return workflow(args, proteins, out)
    except KeyboardInterrupt:
        print('Interrupted. Rerun the same command to resume; check run/STOP first.', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f'Feature workflow failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())


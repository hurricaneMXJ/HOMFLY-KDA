"""Export complete newly generated caches as H45/Z45 inputs, without refitting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import feature_generation as r

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--protein', required=True)
    parser.add_argument('--output', type=Path, required=True, help='New NPZ file')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    pid = args.protein.upper(); policy = r.load_policy()
    if not (args.cache_dir/f'{pid}.sqlite3').exists():
        parser.error('Cache not found')
    target_file = ROOT/'features/processed/targets'/f'{pid}.csv'
    if not target_file.is_file():
        parser.error('Prepared data missing; run python -B codes/prepare_data.py build first')
    targets = r.read_csv(target_file)
    h = np.empty((len(targets), policy['scale_count'])); counts = np.zeros(h.shape, dtype=np.int16)
    for i in range(len(targets)):
        for k in range(policy['scale_count']):
            task = r.load_task(ROOT, pid, i, k, policy)
            with r.cache_store(args.cache_dir, task) as db:
                state = r.get_state(db, task)
            if state['status'] != 'complete':
                raise ValueError(f'Incomplete task: {pid} target={i} scale={k}')
            final = r.aggregate(state, policy)
            h[i,k] = final['feature_float']
            freq = Counter(a['catalog_id'] for a in state['attempts'] if a['status']=='accepted')
            counts[i,k] = sum(n for j,n in freq.items() if state['catalog'][j]['crossings']>0)
    z = h.copy(); z[counts==0] = 10000.
    with args.output.open('xb') as f:
        np.savez_compressed(f, H45=h, Z45=z, crossing_counts=counts, zero_crossing_mask=counts==0,
            y=np.array([float(t['b_factor']) for t in targets]),
            target_index=np.array([int(t['target_index']) for t in targets]),
            geometry_index=np.array([int(t['geometry_index']) for t in targets]))
    print(json.dumps(dict(protein=pid, residues=len(targets), scales=h.shape[1], output=str(args.output))))

if __name__ == '__main__':
    main()

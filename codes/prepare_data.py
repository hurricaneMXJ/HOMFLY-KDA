#!/usr/bin/env python3
"""Deterministic CA extraction for the bundled 364-PDB benchmark (stdlib only)."""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ['protein_id', 'model_ordinal', 'model_serial', 'ter_segment', 'chain',
        'res_seq', 'insertion_code', 'res_name', 'altloc', 'record_type', 'atom_name',
        'element', 'atom_serial', 'x', 'y', 'z', 'occupancy', 'b_factor', 'source_line']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def site(row):
    return tuple(row[k] for k in ('ter_segment', 'chain', 'res_seq', 'insertion_code'))


def parse_pdb(path, protein_id):
    """Keep all named CA records in model 1 for subsequent chemical filtering."""
    lines = path.read_text(encoding='ascii').splitlines()
    model_starts = [i for i,s in enumerate(lines) if s[:6].strip() == 'MODEL']
    start = model_starts[0]+1 if model_starts else 0
    model_serial = lines[start-1][10:14].strip() if model_starts else '1'
    rows, sites, segment = [], {}, 1
    for i in range(start, len(lines)):
        s = lines[i]
        tag = s[:6].strip()
        if tag in ('ENDMDL', 'END'):
            break
        require(tag != 'MODEL', f'{protein_id}: unexpected nested MODEL')
        if tag == 'TER':
            segment += 1
        if tag not in ('ATOM', 'HETATM') or s[12:16].strip() != 'CA':
            continue
        r = dict(protein_id=protein_id, model_ordinal=1, model_serial=model_serial,
                 ter_segment=segment, chain=s[21:22].strip(), res_seq=int(s[22:26]),
                 insertion_code=s[26:27].strip(), res_name=s[17:20].strip(),
                 altloc=s[16:17].strip(), record_type=tag, atom_name='CA',
                 element=s[76:78].strip().upper(), atom_serial=s[6:11].strip(), source_line=i+1)
        for k,a,b in [('x',30,38),('y',38,46),('z',46,54),('occupancy',54,60),('b_factor',60,66)]:
            r[k] = float(s[a:b])
            require(math.isfinite(r[k]), f'{protein_id}:{i+1}: nonfinite {k}')
        if site(r) not in sites:
            sites[site(r)] = len(sites)+1
        r['_site_order'] = sites[site(r)]
        rows.append(r)
    return rows, lines


def best_conformer(rows):
    """No B-factor or fitted outcome enters this decision."""
    return min(rows, key=lambda r: (-r['occupancy'], r['source_line']))


def select(rows, policy):
    standard = set(policy['standard_amino_acids'])
    modified = set(policy['accepted_nonstandard_amino_acids'])
    targets, candidates = defaultdict(list), defaultdict(list)
    for r in rows:
        if r['element'] != 'C':
            continue
        is_target = r['record_type'] == 'ATOM' and r['res_name'] in standard
        if is_target:
            targets[site(r)].append(r)
        if is_target or r['res_name'] in modified:
            candidates[site(r)].append(r)
    target_by_site = {k:best_conformer(v) for k,v in targets.items()}
    target_rows = sorted(target_by_site.values(), key=lambda r:r['_site_order'])
    geometry = []
    for k, group in candidates.items():
        r = dict(target_by_site[k] if k in target_by_site else best_conformer(group))
        r['geometry_role'] = 'TARGET' if k in target_by_site else 'GEOMETRY_ONLY'
        geometry.append(r)
    geometry.sort(key=lambda r:r['_site_order'])
    for i,r in enumerate(geometry):
        r['geometry_index'] = i
    return target_rows, geometry


def pdb_view(path, rows, lines):
    """Visualization view; CSV row order is authoritative for computation.

    Original atom records, identifiers and altloc letters are preserved. TER is
    included between retained chain/TER segments but does not define our selected
    computational adjacency policy.
    """
    text = ['REMARK 900 SELECTED CA VIEW. USE GEOMETRY CSV ORDER FOR COMPUTATION.']
    previous = None
    for r in rows:
        if previous is not None and (previous['chain'],previous['ter_segment']) != (r['chain'],r['ter_segment']):
            text.append('TER')
        text.append(lines[r['source_line']-1])
        previous = r
    text.extend(['TER','END'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(text)+'\n', encoding='ascii')


def check_inputs(root):
    manifest = read_csv(root/'codes/data_config/input_manifest.csv')
    for r in manifest:
        path = root/r['path']
        require(path.is_file() and sha(path) == r['sha256'], f'Input changed or missing: {r["path"]}')
    return manifest


def build(root, output):
    check_inputs(root)
    policy = json.loads((root/'codes/data_config/selection.json').read_text(encoding='utf-8'))
    roster = read_csv(root/'datasets/rosters/lasso/all_364.csv')
    require(len(roster) == len({r['PDB_ID'] for r in roster}) == 364, 'Invalid roster')
    require(not output.exists(), f'Output already exists; choose a new --output directory: {output}')
    output.mkdir(parents=True)
    marker = output/'INCOMPLETE'
    marker.write_text('Incomplete extraction. Do not use.\n', encoding='utf-8')
    summaries = []
    for item in roster:
        pid = item['PDB_ID']
        records, lines = parse_pdb(root/'datasets/raw_pdb'/f'{pid}.pdb',pid)
        targets, geometry = select(records,policy)
        require(bool(targets), f'{pid}: no target residues')
        index = {r['source_line']:r['geometry_index'] for r in geometry}
        require(len(index) == len({site(r) for r in geometry}), f'{pid}: duplicate geometry site')
        auxiliary = root/'features/auxiliary_csv'/f'{pid}.csv'
        aux_rows = read_csv(auxiliary) if auxiliary.exists() else None
        if aux_rows is not None:
            require(len(aux_rows) == len(targets), f'{pid}: CSV row count mismatch')
        target_output, mapping = [], []
        for i,r in enumerate(targets):
            gi = index[r['source_line']]
            require(all(geometry[gi][k] == r[k] for k in CORE), f'{pid}: target/geometry mismatch')
            if aux_rows is not None:
                require(abs(float(aux_rows[i]['B-factor'])-r['b_factor']) < 1e-7, f'{pid}: CSV B mismatch')
                require(abs(float(aux_rows[i]['occupancy_values'])-r['occupancy']) < 1e-7, f'{pid}: CSV occupancy mismatch')
            target_output.append(dict(r,target_index=i,geometry_index=gi))
            mapping.append(dict(protein_id=pid,target_index=i,geometry_index=gi,
                source_line=r['source_line'],auxiliary_csv_row=i if aux_rows is not None else '',
                auxiliary_csv=f'features/auxiliary_csv/{pid}.csv' if aux_rows is not None else ''))
        write_csv(output/'geometry'/f'{pid}.csv',geometry,['geometry_index','geometry_role']+CORE)
        write_csv(output/'targets'/f'{pid}.csv',target_output,['target_index','geometry_index']+CORE)
        write_csv(output/'mapping'/f'{pid}.csv',mapping,
                  ['protein_id','target_index','geometry_index','source_line','auxiliary_csv_row','auxiliary_csv'])
        pdb_view(output/'ca_pdb'/f'{pid}.pdb',geometry,lines)
        summaries.append(dict(protein_id=pid,geometry_points=len(geometry),target_residues=len(targets),
            geometry_only_points=len(geometry)-len(targets),auxiliary_csv_available=aux_rows is not None))
    totals = dict(proteins=len(summaries),geometry_points=sum(r['geometry_points'] for r in summaries),
        target_residues=sum(r['target_residues'] for r in summaries),
        geometry_only_points=sum(r['geometry_only_points'] for r in summaries),
        auxiliary_csv_proteins=sum(r['auxiliary_csv_available'] for r in summaries))
    require(totals == policy['expected_counts'], f'Unexpected output counts: {totals}')
    write_csv(output/'summary.csv',summaries,list(summaries[0]))
    (output/'dataset.json').write_text(json.dumps(dict(schema_version=1,index_base=0,
        target_definition='Standard amino-acid CA targets; modified residues may supply geometry context',
        connectivity=policy['connectivity'],auxiliary_status=policy['auxiliary_status'],**totals),indent=2)+'\n',encoding='utf-8')
    marker.unlink()
    manifest = [dict(path=str(p.relative_to(output)),sha256=sha(p)) for p in sorted(output.rglob('*')) if p.is_file()]
    write_csv(output/'manifest.csv',manifest,['path','sha256'])
    return totals


def verify(root, reproduce, processed=None):
    check_inputs(root)
    output = processed if processed is not None else root/'features/processed'
    if processed is not None:
        require(output.is_dir(), f'Processed directory not found: {output}')
    if output.exists():
        require(not (output/'INCOMPLETE').exists(), 'Incomplete extraction')
        expected = read_csv(output/'manifest.csv')
        require({str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()} ==
                {r['path'] for r in expected} | {'manifest.csv'}, 'Unexpected/missing processed files')
        for r in expected:
            require(sha(output/r['path']) == r['sha256'], f'Processed file changed: {r["path"]}')
    if reproduce:
        with tempfile.TemporaryDirectory(prefix='homfly-data-reproduce-') as temp:
            rebuilt = Path(temp)/'processed'
            totals = build(root,rebuilt)
            if output.exists():
                require((rebuilt/'manifest.csv').read_bytes() == (output/'manifest.csv').read_bytes(),
                        'Rebuilt outputs differ from local processed data')
                print('Verified inputs and local processed data. Full extraction reproduced byte for byte.')
            else:
                print('Verified inputs and full temporary extraction: ' + json.dumps(totals))
                print('No local processed data to compare; no generated files were retained.')
    elif output.exists():
        print('Verified all inputs and local processed files.')
    else:
        print('Verified all bundled inputs. Run prepare_data.py build before generating protein features.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('build',help='Extract from the bundled raw PDBs into a new directory')
    p.add_argument('--output',type=Path,default=ROOT/'features/processed')
    v = sub.add_parser('verify',help='Verify bundled inputs and local processed data, if present')
    v.add_argument('--processed-dir',type=Path,help='Verify an existing custom build directory')
    v.add_argument('--reproduce',action='store_true',help='Rebuild temporarily; compare bytes when local processed data exist')
    args = parser.parse_args()
    if args.command == 'build':
        print(json.dumps(build(ROOT,args.output.resolve()),indent=2))
    else:
        verify(ROOT,args.reproduce,args.processed_dir.resolve() if args.processed_dir else None)


if __name__ == '__main__':
    main()

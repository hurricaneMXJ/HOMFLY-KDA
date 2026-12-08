"""Seeded HOMFLY feature tasks with resumable checkpoints and fixed sampling policy."""

from decimal import Decimal, InvalidOperation
import hashlib
import json
from numbers import Integral

PROTOCOL = 'homfly-projection-seed-v1'


def canonical_radius(value):
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Radius must be a finite nonnegative number') from exc
    if not d.is_finite() or d < 0:
        raise ValueError('Radius must be a finite nonnegative number')
    return '0' if d == 0 else format(d.normalize(), 'f')


def projection_seed(master_seed, protein_id, target_id, inner, outer):
    """SHA256 canonical UTF-8 JSON, first eight digest bytes, big-endian.

    target_id is the existing eight-field JSON identity from the unified target
    table: protein/model/TER/chain/resSeq/insertion-code/residue-name/altloc.
    No B-factor, fit outcome, task index, worker ID, alpha/z, or count enters it.
    Keeping count out permits shared direction prefixes across projection budgets.
    """
    if isinstance(master_seed,bool) or not isinstance(master_seed,Integral) or master_seed < 0:
        raise ValueError('master_seed must be a nonnegative integer')
    pid = protein_id.upper()
    identity = json.loads(target_id)
    if not isinstance(identity,list) or len(identity) != 8 or identity[0] != pid:
        raise ValueError('target_id must be the matching eight-field target identity')
    rin, rout = canonical_radius(inner), canonical_radius(outer)
    if Decimal(rin) >= Decimal(rout):
        raise ValueError('Require inner < outer')
    payload = json.dumps(dict(protocol=PROTOCOL,master_seed=int(master_seed),protein_id=pid,
        target_identity=identity,inner_A=rin,outer_A=rout),sort_keys=True,
        ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import sqlite3
import sys
import time
import zlib

import numpy as np
import scipy
import sympy as sp
from homfly import (
    extract_local_geometry, projected_polynomial, sample_sphere_directions,
    DegenerateProjection, StateBudgetExceeded, a, z)
from homfly import curves_from_coordinates


class CacheMismatch(RuntimeError):
    pass


class CacheCorrupt(RuntimeError):
    pass


class ResourceTimeout(BaseException):
    pass


class GracefulStop(BaseException):
    pass


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def load_policy(path=None):
    p=json.loads((Path(path) if path else Path(__file__).with_name('feature_policy.json')).read_text())
    for key in ('successful_projections','max_attempts','max_states','checkpoint_every_attempts','scale_count'):
        if type(p[key]) is not int or p[key]<1:
            raise ValueError('Invalid policy '+key)
    if p['max_attempts']<p['successful_projections']:
        raise ValueError('max_attempts < successful_projections')
    for key in ('projection_timeout_seconds','invocation_timeout_seconds','geometry_tolerance'):
        if not math.isfinite(p[key]) or p[key]<=0:
            raise ValueError('Invalid policy '+key)
    for key in ('alpha','z','epsilon','inner_start_A','shell_width_A','step_A'):
        d=Decimal(p[key])
        if not d.is_finite() or (d<=0 if key!='inner_start_A' else d<0):
            raise ValueError('Invalid policy '+key)
    return p


def code_fingerprints():
    base=Path(__file__).resolve().parent
    return {name:digest((base/name).read_bytes())
            for name in ('feature_generation.py','homfly.py')}


def load_task(package,protein_id,target_index,scale_index,policy):
    pid=protein_id.upper()
    if len(pid)!=4 or not pid.isalnum():
        raise ValueError('Expected four-character PDB ID')
    if not 0<=scale_index<policy['scale_count']:
        raise ValueError('Invalid scale index')
    gfile=Path(package)/'features/processed/geometry'/f'{pid}.csv'
    tfile=Path(package)/'features/processed/targets'/f'{pid}.csv'
    if not gfile.is_file() or not tfile.is_file():
        raise FileNotFoundError('Prepared protein data missing. From the package directory, run: '
                                'python -B codes/prepare_data.py build')
    grows,trows=read_csv(gfile),read_csv(tfile)
    if not 0<=target_index<len(trows):
        raise ValueError('Invalid target index')
    target=trows[target_index]
    center=int(target['geometry_index'])
    if any(grows[center][k]!=target[k] for k in ('protein_id','source_line','res_name','altloc','x','y','z')):
        raise ValueError('Target/geometry identity mismatch')
    identity=[pid,int(target['model_ordinal']),int(target['ter_segment']),target['chain'],
              int(target['res_seq']),target['insertion_code'],target['res_name'],target['altloc']]
    inner=Decimal(policy['inner_start_A'])+scale_index*Decimal(policy['step_A'])
    outer=inner+Decimal(policy['shell_width_A'])
    seed=projection_seed(policy['master_seed'],pid,json.dumps(identity),inner,outer)
    directions=sample_sphere_directions(policy['max_attempts'],seed=seed)
    base_context=dict(schema=1,protein_id=pid,policy=policy,
        geometry_file_sha256=digest(gfile.read_bytes()),target_file_sha256=digest(tfile.read_bytes()),
        code_sha256=code_fingerprints(),environment=dict(python=platform.python_version(),
            numpy=np.__version__,scipy=scipy.__version__,sympy=sp.__version__,platform=platform.platform()))
    task_context=dict(target_index=target_index,target_identity=identity,geometry_index=center,
        scale_index=scale_index,inner_A=str(inner),outer_A=str(outer),seed=seed,
        direction_plan_sha256=digest(np.asarray(directions,dtype='<f8').tobytes()))
    return dict(base=base_context,context=task_context,directions=directions,
        coords=np.array([[float(r[k]) for k in ('x','y','z')] for r in grows]),
        task_key=f't{target_index:06d}_s{scale_index:03d}')


def encode_polynomial(expr):
    result=[]
    for term in sp.expand(expr).as_ordered_terms():
        if term==0:
            continue
        powers=term.as_powers_dict();ae=powers.get(a,sp.S.Zero);ze=powers.get(z,sp.S.Zero)
        if not ae.is_Integer or not ze.is_Integer:
            raise ValueError('Non-Laurent polynomial')
        coefficient=sp.cancel(term/(a**ae*z**ze))
        if not coefficient.is_Rational:
            raise ValueError('Nonrational coefficient')
        numerator,denominator=coefficient.as_numer_denom()
        result.append([int(ae),int(ze),int(numerator),int(denominator)])
    return sorted(result)


def decode_polynomial(terms):
    # Never sympify arbitrary cache strings.
    if not isinstance(terms,list):
        raise CacheCorrupt('Invalid polynomial encoding')
    value=sp.S.Zero
    for term in terms:
        if not isinstance(term,list) or len(term)!=4 or any(type(x) is not int for x in term) or term[3]<=0:
            raise CacheCorrupt('Invalid Laurent term')
        ae,ze,n,d=term;value+=sp.Rational(n,d)*a**ae*z**ze
    return sp.expand(value)


def validate_state(state,task):
    if state['context']!=task['context']:
        raise CacheMismatch('Task identity/directions changed; use a new cache directory')
    policy=task['base']['policy'];attempts=state['attempts'];catalog=state['catalog']
    if len(attempts)>policy['max_attempts']:
        raise CacheCorrupt('Too many attempts')
    for i,r in enumerate(attempts):
        if r['index']!=i or r['status'] not in ('accepted','degenerate'):
            raise CacheCorrupt('Noncontiguous or invalid direction log')
        if r['status']=='accepted' and (type(r['catalog_id']) is not int or not 0<=r['catalog_id']<len(catalog)):
            raise CacheCorrupt('Invalid polynomial catalog reference')
    accepted=sum(r['status']=='accepted' for r in attempts)
    if accepted>policy['successful_projections']:
        raise CacheCorrupt('Too many accepted directions')
    for entry in catalog:
        hp=decode_polynomial(entry['H']);pp=decode_polynomial(entry['P'])
        if sp.expand(a**(-entry['writhe'])*hp-pp)!=0:
            raise CacheCorrupt('Per-direction normalization mismatch')
    if state['status']=='complete':
        if accepted!=policy['successful_projections'] or state['result']!=aggregate(state,policy):
            raise CacheCorrupt('Completed result/count mismatch')
    elif state['result'] is not None:
        raise CacheCorrupt('Incomplete cache contains a final result')


def aggregate(state,policy):
    counts=Counter(r['catalog_id'] for r in state['attempts'] if r['status']=='accepted')
    n=sum(counts.values())
    if n!=policy['successful_projections']:
        raise ValueError('Refusing a partial average')
    mean=sp.expand(sum(count*decode_polynomial(state['catalog'][i]['P']) for i,count in counts.items())/n)
    value=mean.subs({a:sp.Rational(policy['alpha']),z:sp.Rational(policy['z'])})
    feature=1/(abs(value)+sp.Rational(policy['epsilon']))
    if value.is_finite is not True or feature.is_finite is not True:
        raise ValueError('Nonfinite feature')
    return dict(mean_P_terms=encode_polynomial(mean),mean_P_value=str(value),
                feature_exact=str(feature),feature_float=float(feature),successful_projections=n)


@contextmanager
def cache_store(cache_dir,task):
    root=Path(cache_dir);root.mkdir(parents=True,exist_ok=True)
    pid=task['base']['protein_id']
    with (root/f'{pid}.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'{pid}: another writer holds the cache lock') from exc
        db=sqlite3.connect(root/f'{pid}.sqlite3',timeout=5)
        try:
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, context BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS tasks (task_key TEXT PRIMARY KEY, sha256 TEXT NOT NULL, payload BLOB NOT NULL)')
            existing=db.execute('SELECT context FROM meta WHERE id=1').fetchone()
            encoded=canonical(task['base'])
            if existing is not None and bytes(existing[0])!=encoded:
                raise CacheMismatch('Input, parameters, code or environment changed; cache reuse refused')
            if existing is None:
                with db:db.execute('INSERT INTO meta VALUES (1,?)',(encoded,))
            yield db
        finally:
            db.close()
            fcntl.flock(lock,fcntl.LOCK_UN)


def get_state(db,task):
    row=db.execute('SELECT sha256,payload FROM tasks WHERE task_key=?',(task['task_key'],)).fetchone()
    if row is None:
        return dict(context=task['context'],status='running',attempts=[],catalog=[],events=[],result=None)
    try:
        raw=zlib.decompress(row[1])
        if digest(raw)!=row[0]:
            raise CacheCorrupt('Checkpoint SHA256 mismatch')
        state=json.loads(raw)
        validate_state(state,task)
        return state
    except (CacheMismatch,CacheCorrupt):
        raise
    except Exception as exc:
        raise CacheCorrupt('Invalid checkpoint') from exc


def put_state(db,task,state,notify=None):
    raw=canonical(state)
    with db:
        db.execute('INSERT OR REPLACE INTO tasks VALUES (?,?,?)',
                   (task['task_key'],digest(raw),zlib.compress(raw)))
    if notify:
        notify(dict(event='checkpoint',task_key=task['task_key'],status=state['status'],
                    attempts=len(state['attempts']),accepted=sum(r['status']=='accepted' for r in state['attempts'])))


@contextmanager
def time_limit(seconds):
    def handler(signum,frame):
        raise ResourceTimeout()
    old=signal.signal(signal.SIGALRM,handler)
    signal.setitimer(signal.ITIMER_REAL,seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def run_task(task,cache_dir,*,pause_after_attempts=None,retry_blocked=False,notify=None):
    policy=task['base']['policy']
    with cache_store(cache_dir,task) as db:
        state=get_state(db,task)
        if state['status']=='complete':
            return dict(state,cache_hit=True,computed_this_invocation=0)
        if state['status'] in ('blocked','exhausted') and not retry_blocked:
            return dict(state,cache_hit=True,computed_this_invocation=0)
        if state['status']=='exhausted':
            return dict(state,cache_hit=True,computed_this_invocation=0)
        start_index=len(state['attempts']);started=time.monotonic()
        state['status']='running'
        def save():
            put_state(db,task,state,notify)
        def block(kind,detail):
            state['status']='blocked'
            state['result']=None
            state['events'].append(dict(kind=kind,direction_index=len(state['attempts']),detail=detail))
            save()
        save()  # Initializes provenance before any projection is attempted.
        current_phase='geometry'
        try:
            with time_limit(policy['invocation_timeout_seconds']):
                local=extract_local_geometry(task['coords'],task['context']['geometry_index'],
                    float(task['context']['inner_A']),float(task['context']['outer_A']))
                curves,flags,paths=curves_from_coordinates(local.points,local.neighbours)
            state['geometry_sha256']=digest(canonical(dict(points=local.points,neighbours=local.neighbours)))
            state['geometry_summary']=dict(vertices=len(local.points),components=len(curves),
                                          source_paths=paths)
            accepted=sum(r['status']=='accepted' for r in state['attempts'])
            catalog_index={canonical(entry):i for i,entry in enumerate(state['catalog'])}
            while accepted<policy['successful_projections'] and len(state['attempts'])<policy['max_attempts']:
                remaining=policy['invocation_timeout_seconds']-(time.monotonic()-started)
                if remaining<=0:
                    block('task_timeout','Invocation wall-time budget reached; same direction remains pending')
                    break
                index=len(state['attempts']);current_phase='projection'
                try:
                    with time_limit(min(policy['projection_timeout_seconds'],remaining)):
                        result=projected_polynomial(curves,task['directions'][index],closed=flags,
                            component_order=list(range(len(curves))),max_states=policy['max_states'],
                            tolerance=policy['geometry_tolerance'])
                        entry=dict(H=encode_polynomial(result.H),P=encode_polynomial(result.P),
                            writhe=result.original_writhe,crossings=result.crossings,leaf_count=len(result.trace.leaves))
                        key=canonical(entry)
                        if key not in catalog_index:
                            catalog_index[key]=len(state['catalog']);state['catalog'].append(entry)
                        state['attempts'].append(dict(index=index,status='accepted',catalog_id=catalog_index[key]))
                        accepted+=1
                except DegenerateProjection as exc:
                    state['attempts'].append(dict(index=index,status='degenerate',reason=str(exc)))
                if len(state['attempts'])%policy['checkpoint_every_attempts']==0:
                    save()
                if pause_after_attempts is not None and len(state['attempts'])-start_index>=pause_after_attempts:
                    state['status']='paused';save();break
            if accepted==policy['successful_projections']:
                current_phase='aggregation'
                remaining=policy['invocation_timeout_seconds']-(time.monotonic()-started)
                if remaining<=0:
                    block('task_timeout','All projections saved; aggregation remains pending')
                else:
                    with time_limit(remaining):
                        final_result=aggregate(state,policy)
                    state.update(result=final_result,status='complete');save()
            elif state['status']=='running':
                state['status']='exhausted'
                state['events'].append(dict(kind='attempt_budget_exhausted',accepted=accepted))
                save()
        except ResourceTimeout:
            block('timeout',f'{current_phase}: time budget reached; no direction was skipped')
        except StateBudgetExceeded as exc:
            block('state_limit',str(exc))
        except (KeyboardInterrupt,GracefulStop):
            if state['status']!='complete':
                state.update(status='paused',result=None)
            state['events'].append(dict(kind='interrupted',direction_index=len(state['attempts'])))
            save()
        except Exception as exc:
            block('evaluation_error',f'{type(exc).__name__}: {exc}')
        return dict(state,cache_hit=False,computed_this_invocation=len(state['attempts'])-start_index)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-package',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--protein',required=True)
    parser.add_argument('--target-index',type=int,required=True,help='Zero-based target index')
    parser.add_argument('--scale-index',type=int,required=True,help='Zero-based scale index, 0..44')
    parser.add_argument('--policy',type=Path)
    parser.add_argument('--pause-after-attempts',type=int)
    parser.add_argument('--retry-blocked',action='store_true',help='Explicitly retry the same blocked direction')
    parser.add_argument('--notify-checkpoints',action='store_true')
    args=parser.parse_args(argv)
    def stop(signum,frame):
        raise GracefulStop()
    old=signal.signal(signal.SIGTERM,stop)
    try:
        policy=load_policy(args.policy)
        task=load_task(args.data_package,args.protein,args.target_index,args.scale_index,policy)
        notify=(lambda value:print(json.dumps(value),flush=True)) if args.notify_checkpoints else None
        state=run_task(task,args.cache_dir,pause_after_attempts=args.pause_after_attempts,
                       retry_blocked=args.retry_blocked,notify=notify)
        print(json.dumps(dict(status=state['status'],task_key=task['task_key'],seed=task['context']['seed'],
            attempted=len(state['attempts']),accepted=sum(r['status']=='accepted' for r in state['attempts']),
            cache_hit=state['cache_hit'],computed_this_invocation=state['computed_this_invocation'],
            result=state['result'],last_event=state['events'][-1] if state['events'] else None),ensure_ascii=False),flush=True)
        return 0 if state['status']=='complete' else (3 if state['status']=='paused' else 2)
    except (CacheMismatch,CacheCorrupt,ValueError,RuntimeError,sqlite3.Error) as exc:
        print(json.dumps(dict(status='refused',error=f'{type(exc).__name__}: {exc}')),file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM,old)


if __name__=='__main__':
    sys.exit(main())

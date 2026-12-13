"""Compare native ASC evaluation to our integer trigger and tie convention.

Run after preparing the two ASC NPZ banks with maj/asc_data.py.

    python3 -B maj/asc_native.py --cache ../exp_idea4_gp_condorcet/data \
        --offline --data data/maj --out results/maj/asc_native.json

This is a released-order replication, not a randomized benchmark estimate.
The authors' evaluator is invoked separately for each row to avoid cancellation
of implementation errors. No unverified Python source is executed.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import asc_data
    from .score import trigger, run
else:
    import asc_data
    from score import trigger, run


ROOT = Path(__file__).resolve().parents[1]
CAP = asc_data.CAP


def require(ok, context):
    if not ok:
        raise AssertionError(context)


def integer_policy(rows, beta):
    # Counter's order preserves the upstream tie break by first occurrence.
    counts, first = Counter(), {}
    for calls,(v,grade,_) in enumerate(rows,1):
        if v < 0:
            continue
        counts[v] += 1
        first.setdefault(v,grade)
        if beta and calls < len(rows):
            top = counts.most_common(2)
            a = top[0][1]
            b = top[1][1] if len(top)==2 else 0
            if trigger('asc95',a,b):
                break
    if not counts:
        return calls,0,Fraction(0),False
    leaders = [v for v,c in counts.items() if c==max(counts.values())]
    # Numeric tolerance and string stripping belong to the authors' scorer.
    # Each parsed key must have a consistent grade in this particular corpus.
    require(all(first[v]==grade for v,grade,_ in rows[:calls] if v>=0),'conflicting grades')
    return calls, first[leaders[0]], Fraction(sum(first[v] for v in leaders),len(leaders)), len(leaders)>1


def summarize(t):
    n = t['rows']
    if not n:
        return {'rows':0}
    return dict(rows=n,calls=t['calls'],mean_calls=t['calls']/n,
                native_correct=t['native'],native_accuracy_pct=100*t['native']/n,
                uniform_accuracy_pct=float(100*t['uniform']/n),
                uniform_minus_native_pp=float(100*(t['uniform']-t['native'])/n),
                terminal_ties=t['ties'],changed_grades=t['changed'],early_exits=t['early'],
                stop_mismatches=t['stop_mismatch'],grade_mismatches=t['grade_mismatch'],
                callback_mismatches=t['callback_mismatch'])


def replicate(data,cache,offline):
    args = SimpleNamespace(out=data,cache=cache,offline=offline)
    archive = asc_data.get(args,'asc/outputs.zip',asc_data.URL,asc_data.SHA,limit=71840143)
    parse = asc_data.singleton_grader(args)
    asc, evaluator = sys.modules['adaptive_consistency'],sys.modules['scripts.eval_outputs']
    policies = dict(sc=asc.AC(max_gens=1000,stop_criteria=asc.stop_criteria_dict['always_false']()),
                    asc95=asc.AC(max_gens=1000,stop_criteria=asc.BetaStoppingCriteria(conf_thresh=.95)))
    banks,hashes = {},{}
    for slug in asc_data.MODELS.values():
        path = data/('asc-'+slug+'.npz')
        hashes[slug] = sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as f:
            banks[slug] = {k:f[k] for k in ('group','grade','tokens','ids','task','seed')}
    totals,idx,lengths = defaultdict(lambda:defaultdict(Counter)),Counter(),Counter()
    rng = np.random.default_rng(19299)  # raw scoring and full evaluation ignore this audit coin
    members = {}
    with ZipFile(archive) as z:
        files = sorted(m.filename for m in z.infolist() if not m.is_dir())
        require(len(files)==len(set(files))==76,'file inventory')
        for name in files:
            model,task,seed = asc_data.MEMBER.fullmatch(name).groups()
            slug = asc_data.MODELS[model]
            bank = banks[slug]
            strings = not any(k in name for k in ('gsm','asdiv','svamp'))
            counts = defaultdict(Counter)
            with z.open(name) as stream:
                for line in stream:
                    record = json.loads(line)
                    size = len(record['answers'])
                    require(size==len(record['scores'])==len(record['generation']),'row width')
                    lengths[size] += 1
                    good = size>=CAP
                    # Verify bank alignment and the complete answer-key partition,
                    # not just whether the winning candidate was graded correctly.
                    keys,rows = {},[]
                    for raw in record['answers'][:CAP]:
                        key,g = parse(raw,record['target'],strings)
                        rows.append((-1 if key is None else keys.setdefault(key,len(keys)),int(g),1))
                    if good:
                        j = idx[slug]
                        require(bank['ids'][j]==asc_data.cluster_id(record,task)
                                and bank['task'][j]==task and bank['seed'][j]==int(seed),'misaligned row')
                        expected = list(zip(bank['group'][j].tolist(),bank['grade'][j].tolist(),
                                            bank['tokens'][j].tolist()))
                        require(expected==rows,'cached class/grade/charge mismatch')
                        idx[slug] += 1
                    partitions = ['release',slug+'_release']
                    if good:
                        partitions.extend(['eligible',slug+'_eligible'])
                    else:
                        partitions.append('short')
                    for rule,ac in policies.items():
                        native,n,paid = evaluator.main([record],ac,max_gens=CAP,eval_as_str=strings)
                        require(n==1 and native in (0,1) and 1<=paid<=len(rows),'unexpected native output')
                        beta = rule=='asc95'
                        t,y,uniform,tied = integer_policy(rows,beta)
                        value,calls,fee,early = run(len(rows),'asc95',iter(rows).__next__,rng,
                                                    audit=0.,method='raw' if beta else 'full')
                        obs = Counter(rows=1,native=native,calls=paid,uniform=uniform,ties=int(tied),
                            changed=int(uniform!=native),early=int(paid<len(rows)),
                            stop_mismatch=int(t!=paid),grade_mismatch=int(native!=y),
                            callback_mismatch=int(calls!=paid or fee!=paid or early!=(paid<len(rows))
                                                  or abs(value-float(uniform))>1.e-12))
                        for part in partitions:
                            totals[part][rule].update(obs)
                        if good:
                            counts[rule].update(obs)
            members[name] = {rule:summarize(counts[rule]) for rule in policies}
            if len(members)%10==0:
                print('Verified',len(members),'files and',sum(idx.values()),'eligible rows',flush=True)
    require(lengths=={1:281,40:45165,64:4745},'inventory widths')
    require(all(idx[s]==len(banks[s]['ids']) for s in banks),'bank inventory')
    summary = {k:{rule:summarize(v[rule]) for rule in policies} for k,v in totals.items()}
    return dict(scope='Original order, no shuffling. Per-item comparisons with pinned upstream '
                'scripts/eval_outputs.py main. All release rows capped at 40, including the 281 '
                'one-call records. Eligible rows and per-file tables omit shorter records. '
                'Repeated seeds count separately. Costs are calls only.',
        policy='sc uses always_false. asc95 uses beta at .95. Both use the upstream parser and '
               'Counter first-occurrence tie break. Uniform instead averages all tied leaders '
               'when the budget is exhausted. The callback is checked against uniform scoring.',
        repository='https://github.com/'+asc_data.REPO+'/tree/'+asc_data.REV,
        source_sha256=asc_data.UPSTREAM,archive_sha256=asc_data.SHA,bank_sha256=hashes,
        widths=dict(lengths),files=len(files),summary=summary,eligible_files=members)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/maj')
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'results/maj/asc_native.json')
    a = parser.parse_args()
    result = replicate(a.data,a.cache,a.offline)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['summary']['eligible'],indent=2))
    for rule,row in result['summary']['release'].items():
        require(row['stop_mismatches']==row['grade_mismatches']==row['callback_mismatches']==0,
                (rule,'see output for native parity failures'))

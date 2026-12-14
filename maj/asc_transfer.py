"""Call-based assessment of the ASC authors' original task/seed groups.
See asc_transfer_protocol.md. Derived scores only. No response text is exported.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean as mean
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from . import asc_data, score, screen

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/maj'
PLAN = ROOT/'maj/asc_transfer_protocol.md'
WINDOWS = {'first32':(0,32),'next32':(32,64),'tail24':(40,64)}
ADJ = ('veto4','combined')
METHODS = ('veto4_raw','veto4','combined_raw','combined','asc90','asc95','f2r')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def profiles(hist,missing):
    """Label-renaming invariance for classes with a single grade."""
    g,y=[],[]
    for j,(n,v) in enumerate(hist):
        g.extend([j]*n)
        y.extend([v]*n)
    g.extend([-1]*missing)
    y.extend([0]*missing)
    K=len(g)
    fee=[1]*K
    ans={}
    for key in ('veto4','combined','asc90','asc95','f2r'):
        if key=='combined':
            panel=screen.design(g,y,fee,K//2,'combined')
        else:
            panel=score.panel(g,y,fee,key)
        assert panel.full_tokens==K and panel.calls==panel.tokens
        b,r,q=panel.bias,panel.risk,1-panel.early
        assert 0<=q<=1 and r>=b*b
        if key in ADJ:
            assert q or not b
            extra=q*(panel.complete(0)-panel.target)**2
            assert b+q*(panel.complete(0)-panel.target)==0
            ans[key]=(0.,float(r+extra),float(panel.calls),float(q))
            key+='_raw'
        ans[key]=(float(b),float(r-b*b),float(panel.calls),float(q))
        if len(ans)==2:
            target=panel.target
        assert target==panel.target
    return float(target),ans


def signature(rows):
    counts=Counter(v for v,g in rows if v>=0)
    marks={v:g for v,g in rows if v>=0}
    assert all(marks[v]==g if v>=0 else g==0 for v,g in rows)
    hist=tuple(sorted((n,marks[v]) for v,n in counts.items()))
    k=len(rows)
    return hist,k-sum(counts.values())


def release_order(rows,key):
    votes=Counter()
    labels={}
    for n,(v,g) in enumerate(rows,1):
        if v<0:
            continue
        votes[v]+=1
        labels[v]=g
        if key!='full':
            top=votes.most_common(2)
            a,b=top[0][1],top[1][1] if len(top)>1 else 0
            if score.trigger(key,a,b):
                break
    if not votes:
        return n,0,0.,False
    top=votes.most_common()
    marks=[labels[v] for v,c in top if c==top[0][1]]
    return n,marks[0],mean(marks),len(marks)>1


def metric(values,K):
    b,v,c,q=zip(*values)
    n=len(b)
    B=mean(b)
    ss=fsum(x*x for x in b)
    P=(fsum(b)**2-ss)/(n*(n-1))
    R=mean(v)+ss/n
    result=dict(bias_pp=100*B,rmse_pp=100*sqrt(mean(v)/n+B*B),
                saving_pct=100*(1-mean(c)/K),calls=mean(c),
                completion_pct=100*mean(q),never_complete=q.count(0.),
                mean_sq_error=R,pair=P,subsets={})
    for m in sorted({30,100,250,500,1000,n}):
        if m>n:
            continue
        # Subsets target their own full-vote mean, never the original task's mean.
        risk=(R+(m-1)*P)/m
        check=mean(v)/m+B*B+(ss-n*B*B)/(n-1)*(1/m-1/n)
        assert abs(risk-check)<1.e-13 and risk>=-1.e-14
        result['subsets'][m]=100*sqrt(max(0.,risk))
    return result


def summarize(cells):
    out=dict(conditions=len(cells),rows=sum(r['n'] for r in cells),methods={})
    for key in METHODS:
        ms=[r['methods'][key] for r in cells]
        out['methods'][key]=dict(saving_pct=mean(m['saving_pct'] for m in ms),
                          rmse_pp=sqrt(mean(m['rmse_pp']**2 for m in ms)),
                          mean_abs_bias_pp=mean(abs(m['bias_pp']) for m in ms),
                          passed=sum(m['saving_pct']>=25 and m['rmse_pp']<=.5 for m in ms))
    for key in ADJ:
        diff=[r['methods'][key+'_raw']['rmse_pp']-r['methods'][key]['rmse_pp'] for r in cells]
        out['methods'][key].update(lower=sum(v>1e-10 for v in diff),
            higher=sum(v< -1e-10 for v in diff),tied=sum(abs(v)<=1e-10 for v in diff))
    return out


def summary(cells):
    cfg={}
    for field in ('task','model'):
        cfg[field]={k:summarize([c for c in cells if c[field]==k]) for k in sorted({c[field] for c in cells})}
    cfg['overall']=summarize(cells)
    cfg['equal_task']={}
    for method in METHODS:
        rows=[r['methods'][method] for r in cfg['task'].values()]
        cfg['equal_task'][method]=dict(saving_pct=mean(m['saving_pct'] for m in rows),
            rmse_pp=sqrt(mean(m['rmse_pp']**2 for m in rows)))
    return cfg


def run(args):
    assert __debug__
    archive=asc_data.get(args,'asc/outputs.zip',asc_data.URL,asc_data.SHA,limit=71840143)
    parse=asc_data.singleton_grader(args)
    asc=sys.modules['adaptive_consistency']
    native=sys.modules['scripts.eval_outputs']
    policies={name:asc.AC(max_gens=1000,stop_criteria=criterion) for name,criterion in [
        ('full',asc.stop_criteria_dict['always_false']()),
        ('asc90',asc.BetaStoppingCriteria(conf_thresh=.90)),
        ('asc95',asc.BetaStoppingCriteria(conf_thresh=.95))]}
    cache={}
    offsets=Counter()
    old=json.loads((BASE/'asc_native.json').read_bytes())
    assert old['archive_sha256']==asc_data.SHA and old['source_sha256']==asc_data.UPSTREAM
    prior=json.loads((BASE/'tasks.json').read_bytes())
    for slug in asc_data.MODELS.values():
        path=args.out/f'asc-{slug}.npz'
        assert digest(path)==old['bank_sha256'][slug]
        with np.load(path,allow_pickle=False) as arr:
            cache[slug]={k:arr[k] for k in ('group','grade','task','seed','ids')}
    out=dict(protocol_sha256=digest(PLAN),archive_sha256=asc_data.SHA,
        source_revision=asc_data.REV,upstream_sha256=asc_data.UPSTREAM,
        asc_native_sha256=digest(BASE/'asc_native.json'),tasks_sha256=digest(BASE/'tasks.json'),
        unit='one call per response, including unparsed attempts',
        scope='Reused prompts. Existing archive analyses examined the first 40 slots. '
              'next32 overlaps the earlier analysis by eight votes and tail24 by 24 votes. '
              'Repeated seeds are descriptive groups. No token or speed claim.',
        conditions={w:[] for w in WINDOWS},summaries={},inventory=Counter(),reuse={})
    allids=defaultdict(set)
    seen=defaultdict(dict)
    ordered=defaultdict(lambda:defaultdict(Counter))
    with ZipFile(archive) as z:
        files=sorted(p.filename for p in z.infolist() if not p.is_dir())
        assert len(files)==76
        for file_ix,name in enumerate(files):
            model,task,seed=asc_data.MEMBER.fullmatch(name).groups()
            slug=asc_data.MODELS[model]
            strings=not any(s in name for s in ('gsm','asdiv','svamp'))
            source=cache[slug]
            eligible=[]
            excluded=0
            with z.open(name) as stream:
                for line in stream:
                    raw=json.loads(line)
                    width=len(raw['answers'])
                    assert len(raw['generation'])==width==len(raw['scores'])
                    out['inventory'][width]+=1
                    if width<32:
                        excluded+=1
                        continue
                    id_=asc_data.cluster_id(raw,task)
                    allids[slug].add(id_)
                    groups={}
                    rows=[]
                    for a in raw['answers']:
                        tag,mark=parse(a,raw['target'],strings)
                        v=-1 if tag is None else groups.setdefault(tag,len(groups))
                        rows.append((v,int(mark)))
                    j=offsets[slug]
                    offsets[slug]+=1
                    assert id_==source['ids'][j] and task==source['task'][j] and int(seed)==source['seed'][j]
                    assert list(zip(source['group'][j].tolist(),source['grade'][j].tolist()))==rows[:40]
                    eligible.append((raw,id_,rows))
            assert len(eligible)==old['eligible_files'][name]['sc']['rows']
            prev=prior[f'asc-{slug}/40'][f'{task}/{seed}']['veto4']
            assert prev['n']==len(eligible)
            for w,(start,end) in WINDOWS.items():
                K=end-start
                stats=Counter()
                values=[]
                ids=set()
                sourcekey=slug,task,w
                for raw,id_,full in eligible:
                    if len(full)<end:
                        continue
                    rows=full[start:end]
                    meta={k:raw[k][start:end] for k in ('answers','scores')}
                    meta['target']=raw['target']
                    # Cross-file repeats are counted within a configuration and task.
                    for col in ('answers','generation'):
                        seq=raw[col][start:end]
                        h=sha256(json.dumps(seq,sort_keys=True,ensure_ascii=False).encode()).digest()
                        token=(id_,col,h)
                        if token in seen[sourcekey] and seen[sourcekey][token]!=seed:
                            stats['repeated_'+col+'_across_seeds']+=1
                        seen[sourcekey].setdefault(token,seed)
                    if id_ in ids:
                        stats['repeated_ids_in_file']+=1
                    ids.add(id_)
                    stats['invalid']+=sum(v==-1 for v,g in rows)
                    truth,ms=profiles(*signature(rows))
                    values.append((truth,ms))
                    for key,ac in policies.items():
                        correct,n,calls=native.main([meta],ac,max_gens=K,eval_as_str=strings)
                        expected,grade,uniform,tie=release_order(rows,key)
                        assert n==1 and calls==expected and grade==correct
                        if key=='full':
                            assert uniform==truth
                        obs=Counter(rows=1,correct=correct,calls=calls,terminal_ties=int(tie),
                                    tie_changed=int(grade!=uniform))
                        ordered[w][key].update(obs)
                if not values:
                    continue
                assert len(values)==len(eligible)
                row=dict(model=slug,task=task,seed=int(seed),n=len(values),K=K,excluded=excluded,
                    distinct=len(ids),target_pct=100*mean(t for t,_ in values),stats=dict(stats),methods={})
                for key in METHODS:
                    row['methods'][key]=metric([v[key] for _,v in values],K)
                for key in ADJ:
                    assert row['methods'][key]['saving_pct']==row['methods'][key+'_raw']['saving_pct']
                out['conditions'][w].append(row)
            if (file_ix+1)%10==0:
                print('Files checked',file_ix+1,'eligible rows',sum(offsets.values()),flush=True)
    assert out['inventory']=={1:281,40:45165,64:4745}
    assert all(offsets[s]==len(cache[s]['ids']) for s in cache)
    out['reuse']=dict(eligible_rows=sum(offsets.values()),prior_40_rows=sum(offsets.values()),
                      unique_prompt_keys=len(set.union(*allids.values())),
                      shared_model_keys=len(set.intersection(*allids.values())),
                      previously_unseen_eligible_questions=0,
                      previous_40_slots_verified=40*sum(offsets.values()))
    out['release_order_parity']=ordered
    for w,cells in out['conditions'].items():
        assert len(cells)==(76 if w=='first32' else 7)
        summary_w=out['summaries'][w]=summary(cells)
        summary_w['audit_totals']=dict(sum((Counter(r['stats']) for r in cells),Counter()))
        print(w,summary_w['overall'],summary_w['audit_totals'],flush=True)
    args.dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--data',type=Path,default=asc_data.OUT)
    parser.add_argument('--dest',type=Path,default=BASE/'asc_transfer.json')
    args=parser.parse_args()
    run(SimpleNamespace(out=args.data,cache=args.cache,offline=args.offline,dest=args.dest))

"""Independent sensitivity and provenance checks of the short-answer replay.

With --raw the audit reconstructs prompts, re-parses the original receipts and
checks every released panel in slot order. Without it only the public records
and the standard library are needed. Uses no generation or policy imports.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from math import fsum, sqrt, isfinite
from pathlib import Path
import json
import re
import string

from . import fresh_review_exact as exact

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/fresh'
OUT=ROOT/'results/maj'
SRC=ROOT/'maj'
TASKS=('nq','obqa','squad')
K=32
CAP=16
N=500


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def text_sha(s):
    return sha256(s.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def normalize(s):
    no_marks=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(?:the|an|a)\b',' ',no_marks).split())


def selected(name):
    import pyarrow.parquet as pq
    source=read(SRC/'fresh_qa_sources.json')[name]
    p=DATA/(name+'.parquet')
    assert digest(p)==source['sha256'] and p.stat().st_size==source['bytes']
    rows=pq.ParquetFile(p).read(use_threads=False).to_pylist()
    questions=[r['question_stem' if name=='obqa' else 'question'] for r in rows]
    order=sorted(range(len(rows)),key=lambda i:text_sha(questions[i]))
    seen=set()
    contexts=set()
    items=[]
    for i in order:
        q=questions[i]
        r=rows[i]
        norm=' '.join(q.casefold().split())
        if name!='obqa' and norm in seen:
            continue
        if name=='squad' and r['context'] in contexts:
            continue
        seen.add(norm)
        if name=='nq':
            prompt=f'Question: {q}\nReply with the short answer only, without explanation.'
            refs=r['answer']
        elif name=='squad':
            context=r['context']
            contexts.add(context)
            prompt=f'Passage: {context}\nQuestion: {q}\nReply with only the shortest answer span copied from the passage.'
            refs=r['answers']['text']
        else:
            labels=r['choices']['label']
            assert sorted(labels)==list('ABCD') and r['answerKey'] in labels
            options=[f'{v}. {r["choices"]["text"][j]}' for j,v in enumerate(labels)]
            prompt='\n'.join([q,*options,'Select the best answer. Reply with only the capital letter A, B, C, or D.'])
            refs=[r['answerKey']]
        assert refs
        items.append((i,prompt,refs))
        if len(items)==N:
            break
    assert len(items)==N
    if name=='obqa':
        assert len(rows)==N
    return items


def check_prefix(ids,task,i,seed,counts):
    """Check the recorded slot order against a necessary inverse-CDF property."""
    import numpy as np
    u=np.random.Generator(np.random.PCG64([seed,TASKS.index(task),i])).random(K*CAP)
    groups=defaultdict(list)
    for slot,seq in enumerate(ids):
        for j,v in enumerate(seq):
            groups[tuple(seq[:j])].append((u[slot*CAP+j],v))
    for group in groups.values():
        if len(group)<2:
            continue
        runs=[v for v,_ in groupby(v for _,v in sorted(group))]
        counts['prefixes_with_repeats']+=1
        counts['prefixes_with_distinct_next_tokens']+=int(len(runs)>1)
        counts['prefix_interval_violations']+=int(len(set(runs))!=len(runs) or len(runs)>20)


def profile(task,root,info,tok):
    from transformers.data.metrics.squad_metrics import normalize_answer,compute_exact
    eos=info['eos']
    eos=set(eos if isinstance(eos,list) else [eos])
    vocab=set(tok.get_vocab().values())
    assert eos<=vocab
    counts=Counter()
    items=selected(task)
    tasks=sorted(items,key=lambda r:len(tok(r[1])['input_ids']))
    batch=info['batch']
    series=root/task
    names=sorted(series.glob('*.json'))
    assert [p.name for p in names]==[f'{j:03d}.json' for j in range(0,N,batch)]
    bank={}
    proof=sha256()

    @lru_cache(maxsize=50000)
    def decode(seq):
        return tok.decode(list(seq),skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()

    for k,path in enumerate(names):
        proof.update(bytes.fromhex(digest(path)))
        rec=read(path)
        assert isfinite(rec['seconds']) and rec['seconds']>0
        key=rec['key']
        assert key['info']==info
        block=tasks[k*batch:(k+1)*batch]
        assert key['indices']==[i for i,p,g in block]
        assert key['prompt_hash']==[text_sha(p) for i,p,g in block]
        assert len(rec['tokens'])==len(block)*K
        for offset,(i,prompt,refs) in enumerate(block):
            seqs=rec['tokens'][offset*K:(offset+1)*K]
            check_prefix(seqs,task,i,info['seed'],counts)
            classes={}
            votes=[]
            assert i not in bank
            for seq in seqs:
                assert 1<=len(seq)<=CAP and all(type(v)==int and v in vocab for v in seq)
                ended=int(seq[-1] in eos)
                assert not eos.intersection(seq[:-1]) and (ended or len(seq)==CAP)
                text=decode(tuple(seq))
                if task=='obqa':
                    label=text[:1] if re.fullmatch(r'[A-D][.)]?',text) else ''
                    g=int(label in refs)
                else:
                    label=normalize(text)
                    assert label==normalize_answer(text)
                    g=int(bool(label) and label in set(map(normalize,refs)))
                    assert g==int(bool(label) and any(compute_exact(a,text) for a in refs))
                v=classes.setdefault(label,len(classes)) if label else -1
                votes.append([v,g,len(seq),ended])
                counts['slots']+=1
                counts['tokens']+=len(seq)
                counts['no_eos']+=1-ended
                counts['empty_or_malformed']+=int(not label)
                counts['strict_invalid']+=int(not ended or not label)
                counts['strict_positive']+=g*ended
                counts['flexible_positive']+=g
            bank[i]=votes
    assert counts['slots']==N*K and len(bank)==N
    print(task,'raw',counts,flush=True)
    assert counts["prefix_interval_violations"]==0
    return {i:bank[i] for i,p,g in items},dict(receipts_sha256=proof.hexdigest(),counts=dict(counts))


def raw(smol,model_dir):
    from transformers import AutoTokenizer
    from transformers.data.metrics import squad_metrics
    root=DATA/('smol' if smol else 'runs')
    model=model_dir or ROOT/'data/dpo/model'
    script=SRC/'fresh_qa_generate.py'
    plan=SRC/'fresh_qa_protocol.md'
    revision='7ae557604adf67be50417f59c2c2f167def9a775'
    weights='fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
    if smol:
        assert model_dir, 'Set --model-dir to the local SmolLM2 directory'
        revision='31b70e2e869a7173562077fd711b654946d38674'
        weights='f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8'
    assert digest(model/'model.safetensors')==weights
    info=read(root/'nq/000.json')['key']['info']
    if smol:
        assert info['wrapper']==digest(SRC/'fresh_smol.py')
        assert info['extension']==digest(SRC/'fresh_smol_protocol.md')
    assert digest(script)==info['code'] and digest(plan)==info['plan']
    assert info['model']==revision and info['seed']==926151
    assert (info['K'],info['cap'],info['top_k'],info['temp'])==(K,CAP,20,.8)
    assert read(model/'generation_config.json')['eos_token_id']==info['eos']
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    report=dict(info=info,weights_sha256=weights,
        model_files={p.name:digest(p) for p in sorted(model.glob('*.json'))},
        source_manifest_sha256=digest(SRC/'fresh_qa_sources.json'),
        squad_metrics_sha256=digest(Path(squad_metrics.__file__)),tasks={})
    bank={}
    for task in TASKS:
        bank[task],report['tasks'][task]=profile(task,root,info,tok)
    return bank,report


def canon(panel):
    labels={}
    out=[]
    assert len(panel)==K
    for v,g,c,e in panel:
        assert type(v)==int and -1<=v<K and g in (0,1) and (v>=0 or g==0)
        assert type(c)==int and 1<=c<=CAP and e in (0,1) and (e or c==CAP)
        out.append((labels.setdefault(v,len(labels)) if v>=0 else -1,int(g),c,int(e)))
    return out


def measure(bank,strict):
    observations=defaultdict(list)
    paid=tied=invalid=correct=empty=0
    targets=[]
    for i in sorted(bank):
        panel=canon(bank[i])
        votes=[(-1,0,c) if strict and not e else (v,g,c) for v,g,c,e in panel]
        paid+=sum(c for v,g,c in votes)
        invalid+=sum(v==-1 for v,g,c in votes)
        correct+=sum(g for v,g,c in votes)
        target,methods=exact.calculate(*exact.key(votes))
        targets.append(target)
        counts=Counter(v for v,g,c in votes if v!=-1)
        empty+=int(not counts)
        tied+=int(bool(counts) and list(counts.values()).count(max(counts.values()))>1)
        for rule,(early,positive,saved,calls) in methods.items():
            p=1-early
            one=positive
            zero=early-one
            error=one*(1-target)-zero*target
            mse=one*(1-target)**2+zero*target**2
            name=rule
            if rule in ('veto4','veto5','combined'):
                delta=-error/p if p else Q(0)
                assert error+p*delta==0
                observations[name].append((0,mse+p*delta**2,saved,calls,p))
                name+='_raw'
            observations[name].append((error,mse-error**2,saved,calls,p))
    out=dict(rows=N,full_tokens=paid,invalid=invalid,positive=correct,ties=tied,empty_panels=empty,
             target_pct=100*fsum(targets)/N,methods={})
    for name,vals in observations.items():
        b,v,t,c,p=zip(*vals)
        bias=100*fsum(b)/N
        var=(100/N)**2*fsum(v)
        out['methods'][name]=dict(bias_pp=bias,rmse_pp=sqrt(var+bias**2),
             saving_pct=100*fsum(t)/paid,call_saving_pct=100*fsum(c)/(N*K),
             variance_pp2=var,completion_pct=100*fsum(p)/N,never_complete=p.count(0))
    return out


def main(args):
    exact.test()
    key='fresh_qa_smol' if args.smol else 'fresh_qa'
    name='fresh_review_smol' if args.smol else 'fresh_review'
    votes=OUT/(key+'_votes.json')
    ref=OUT/(key+'.json')
    out=OUT/(name+'.json')
    result=dict(tasks={})
    if args.raw:
        banks,result['raw']=raw(args.smol,args.model_dir)
    if not args.prepare:
        release=read(votes)
        primary=read(ref)
        assert release['manifest']==digest(SRC/'fresh_qa_sources.json')
        assert release['collection']['plan']==digest(SRC/'fresh_qa_protocol.md')
        assert release['collection']['code']==digest(SRC/'fresh_qa_generate.py')
        if args.smol:
            assert release['collection']['wrapper']==digest(SRC/'fresh_smol.py')
            assert release['collection']['extension']==digest(SRC/'fresh_smol_protocol.md')
        if args.raw:
            assert release['collection']==result['raw']['info']
            assert release['normalizer']==result['raw']['squad_metrics_sha256']
        assert primary['votes_sha256']==digest(votes) and primary['model']==release['model']
        table=release['tasks']
        expected=primary['tasks']
        assert set(table)==set(expected)==set(TASKS)
        result.update(votes_sha256=digest(votes),results_sha256=digest(ref))
        if not args.raw:
            banks={}
        for task in TASKS:
            public={int(i):canon(rows) for i,rows in table[task]}
            assert len(public)==len(table[task])==N
            if args.raw:
                assert list(public)==list(banks[task])
                for i,panel in public.items():
                    assert panel==canon(banks[task][i]),(task,i)
            else:
                banks[task]=public
    for task in TASKS:
        entry=result['tasks'][task]={}
        for mode in ('strict','flexible'):
            entry[mode]=values=measure(banks[task],mode=='strict')
            print(task,mode,values['full_tokens'],values['target_pct'],
                  'margin4',values['methods']['veto4'],flush=True)
            if args.prepare:
                continue
            original=expected[task][mode]
            assert set(values['methods'])==set(original['methods'])
            for method,obs in values['methods'].items():
                old=original['methods'][method]
                for field in ('bias_pp','rmse_pp','saving_pct'):
                    assert abs(old[field]-obs[field])<1e-9, (method,field,old[field],obs[field])
            for field in ('full_tokens','target_pct','invalid','positive','empty_panels'):
                assert abs(original[field]-values[field])<1e-9
            for method in ('veto4','veto5','combined'):
                pair=original['decomposition'][method]
                old=values['methods'][method+'_raw']
                new=values['methods'][method]
                penalty=new['variance_pp2']-old['variance_pp2']
                assert abs(old['bias_pp']**2-pair['bias_sq_removed_pp2'])<1e-9
                assert abs(penalty-pair['variance_added_pp2'])<1e-9
                assert abs(old['bias_pp']**2-penalty-pair['mse_gain_pp2'])<1e-9
    if args.prepare:
        return
    recorded=result['raw'] if args.raw else read(out)['raw']
    assert recorded['info']==release['collection']
    assert recorded['source_manifest_sha256']==release['manifest']
    assert recorded['squad_metrics_sha256']==release['normalizer']
    for task in TASKS:
        raw_counts=recorded['tasks'][task]['counts']
        assert raw_counts['prefix_interval_violations']==0
        assert raw_counts['slots']==expected[task]['slots']==N*K
        assert raw_counts['no_eos']==expected[task]['no_eos']==sum(
            not e for rows in banks[task].values() for v,g,c,e in rows)
        for mode in ('strict','flexible'):
            r=result['tasks'][task][mode]
            assert raw_counts[mode+'_positive']==r['positive']
            assert raw_counts['tokens']==r['full_tokens']
            invalid='strict_invalid' if mode=='strict' else 'empty_or_malformed'
            assert raw_counts[invalid]==r['invalid']
    if args.raw:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        archive=read(out)
        assert archive.pop('raw')
        assert result==archive


def verify():
    from argparse import Namespace
    for smol in (False,True):
        main(Namespace(smol=smol,raw=False,prepare=False,model_dir=None))


if __name__=='__main__':
    assert __debug__
    p=ArgumentParser()
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--smol',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--prepare',action='store_true',help='Check local receipts before the aggregate is ready')
    args=p.parse_args()
    if args.prepare and not args.raw:
        p.error('--prepare requires --raw')
    main(args)

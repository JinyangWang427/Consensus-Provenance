"""Independent audit of the two-model, two-task forecast follow-up.

The standard-library --public path uses only the released vote panels,
forecast and summary. The default path additionally checks every original
batch and reconstructs the held-out split from local source files. Use
--pilot to test only the split and frozen forecast before collection ends.

    python3 -B -m maj.followup_audit --smol-dir "$SMOL_MODEL_DIR"
    python3 -S -B -m maj.followup_audit --public
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from math import fsum, isfinite, sqrt
from pathlib import Path
import json

from . import fresh_review as audit
from . import fresh_review_exact as exact

DATA,OUT,SRC=audit.DATA,audit.OUT,audit.SRC
read,digest=audit.read,audit.digest
PILOT,K,CAP=audit.N,audit.K,audit.CAP
N=3*PILOT
TASKS=('nq','squad')
RULES=('combined','veto4')
PLAN=SRC/'followup_protocol.md'
CODE=SRC/'followup_generate.py'
FORECAST=OUT/'forecast.json'
DEST=OUT/'followup_audit.json'


def near(x,y):
    assert abs(x-y)<1e-9,(x,y)


def split(task):
    """Continue the original selection without resetting either deduplication set."""
    import pyarrow.parquet as pq
    path=DATA/(task+'.parquet')
    src=read(SRC/'fresh_qa_sources.json')[task]
    assert digest(path)==src['sha256'] and path.stat().st_size==src['bytes']
    rows=pq.ParquetFile(path).read(use_threads=False).to_pylist()
    seen=set()
    passages=set()
    chosen=[]
    for i in sorted(range(len(rows)),key=lambda j:audit.text_sha(rows[j]['question'])):
        row=rows[i]
        q=row['question']
        norm=' '.join(q.casefold().split())
        if norm in seen or (task=='squad' and row['context'] in passages):
            continue
        assert norm
        seen.add(norm)
        if task=='squad':
            passage=row['context']
            passages.add(passage)
            prompt=f'Passage: {passage}\nQuestion: {q}\nReply with only the shortest answer span copied from the passage.'
            refs=row['answers']['text']
        else:
            prompt=f'Question: {q}\nReply with the short answer only, without explanation.'
            refs=row['answer']
        assert refs
        chosen.append((i,prompt,refs))
        if len(chosen)==PILOT+N:
            break
    assert len(seen)==len(chosen)==PILOT+N
    if task=='squad':
        assert len(passages)==len(seen)
    assert chosen[:PILOT]==audit.selected(task)
    return chosen


def panels(rows,n):
    bank={i:audit.canon(p) for i,p in rows}
    assert len(bank)==len(rows)==n
    return bank


def verify_forecast(bank,forecast):
    """Use the independent prefix-subset counter to reconstruct all pilot moments."""
    values={k:[] for k in RULES}
    for panel in bank.values():
        rows=[(v,g,c) if e else (-1,0,c) for v,g,c,e in panel]
        y,stats=exact.calculate(*exact.key(rows))
        for key in RULES:
            e,one,_,_=stats[key]
            b=one-e*y
            r=one*(1-y)**2+(e-one)*y**2
            assert e<1 or b==0
            values[key].append((b,r,b*b/(1-e) if e<1 else Q(0)))
    for method in RULES:
        f=forecast[method]
        bs,rs,cs=zip(*values[method])
        b=sum(bs)/PILOT
        r=sum(rs)/PILOT
        c=sum(cs)/PILOT
        pair=(sum(bs)**2-sum(v*v for v in bs))/(PILOT*(PILOT-1))
        for name,value in [('R',r),('C',c),('P',pair),('mean_bias',b),
                           ('predicted_adjusted_pp2',(r+c)*10000/N)]:
            near(f[name],float(value))
        for name,p in [('pairs',pair),('plugin',b*b)]:
            gain=((N-1)*p-c)*10000/N
            near(f[name]['gain_pp2'],float(gain))
            assert f[name]['adjust']==(gain>0)


def inspect_files(tokenizer,task,items,series,info,released):
    from transformers.data.metrics.squad_metrics import normalize_answer,compute_exact
    eos=info['eos']
    eos=set(eos if isinstance(eos,list) else [eos])
    vocab=set(tokenizer.get_vocab().values())
    assert eos<=vocab
    counts=Counter()
    slots=sorted(items,key=lambda r:len(tokenizer(r[1])['input_ids']))
    batch=info['batch']
    paths=sorted(series.glob('*.json'))
    assert [p.name for p in paths]==[f'{j:04d}.json' for j in range(0,N,batch)]
    proof=sha256()
    seen=set()

    @lru_cache(maxsize=50000)
    def decode(seq):
        return tokenizer.decode(list(seq),skip_special_tokens=True,
                                clean_up_tokenization_spaces=False).strip()

    for start,path in zip(range(0,N,batch),paths,strict=True):
        proof.update(bytes.fromhex(digest(path)))
        obj=read(path)
        assert 0<obj['seconds'] and isfinite(obj['seconds'])
        key=obj['key']
        assert key['info']==info
        group=slots[start:start+batch]
        assert key['indices']==[i for i,p,r in group]
        assert key['prompt_hash']==[audit.text_sha(p) for i,p,r in group]
        assert len(obj['tokens'])==K*len(group)
        for j,(i,_,refs) in enumerate(group):
            assert i not in seen
            seen.add(i)
            draws=obj['tokens'][K*j:K*(j+1)]
            audit.check_prefix(draws,task,i,info['seed'],counts)
            labels={}
            reconstructed=[]
            keys=set(map(audit.normalize,refs))
            for seq in draws:
                assert 1<=len(seq)<=CAP and all(type(t)==int and t in vocab for t in seq)
                ended=int(seq[-1] in eos)
                assert not eos.intersection(seq[:-1]) and (ended or len(seq)==CAP)
                answer=decode(tuple(seq))
                label=audit.normalize(answer)
                assert label==normalize_answer(answer)
                grade=int(bool(label) and label in keys)
                assert grade==int(bool(label) and any(compute_exact(a,answer) for a in refs))
                v=labels.setdefault(label,len(labels)) if label else -1
                reconstructed.append((v,grade,len(seq),ended))
                counts.update(dict(slots=1,tokens=len(seq),no_eos=1-ended,
                     strict_invalid=int(not ended or not label),strict_positive=grade*ended,
                     flexible_positive=grade,empty_or_malformed=int(not label)))
            assert reconstructed==released[i],(task,i)
    assert seen==set(released) and counts['slots']==N*K
    assert counts['prefix_interval_violations']==0
    return dict(batches=len(paths),receipts_sha256=proof.hexdigest(),counts=dict(counts))


def combine(bank,pilot_tokens):
    """Integrate three independent order-randomized means at their original weights."""
    blocks=[]
    ids=list(bank)
    for offset in range(0,N,PILOT):
        subset={i:bank[i] for i in ids[offset:offset+PILOT]}
        assert len(subset)==PILOT
        blocks.append(audit.measure(subset,strict=True))
    assert len(blocks)==3
    merged={k:sum(x[k] for x in blocks) for k in
            ('rows','full_tokens','invalid','positive','ties','empty_panels')}
    merged['target_pct']=fsum(x['target_pct'] for x in blocks)/3
    merged['methods']={}
    for rule in blocks[0]['methods']:
        rows=[g['methods'][rule] for g in blocks]
        bias=fsum(r['bias_pp'] for r in rows)/3
        var=fsum(r['variance_pp2'] for r in rows)/9
        saved=fsum(r['saving_pct']*g['full_tokens'] for r,g in zip(rows,blocks))/merged['full_tokens']
        merged['methods'][rule]=dict(bias_pp=bias,variance_pp2=var,rmse_pp=sqrt(bias*bias+var),
            saving_pct=saved,net_saving_pct=saved-100*pilot_tokens/merged['full_tokens'],
            completion_pct=fsum(r['completion_pct'] for r in rows)/3,
            never_complete=sum(r['never_complete'] for r in rows))
    return merged,blocks


def compare(result,primary):
    for field in ('full_tokens','target_pct','invalid','positive','empty_panels'):
        if field in primary:
            near(primary[field],result[field])
    for method,values in result['methods'].items():
        reference=primary['methods'][method]
        for field in ('rmse_pp','bias_pp','saving_pct'):
            near(values[field],reference[field])
        if 'net_saving_pct' in reference and method.removesuffix('_raw') in RULES:
            near(values['net_saving_pct'],reference['net_saving_pct'])


def model_tokenizer(model,previous):
    from transformers import AutoTokenizer
    from transformers.data.metrics import squad_metrics
    assert digest(model/'model.safetensors')==previous['weights_sha256']
    assert digest(Path(squad_metrics.__file__))==previous['squad_metrics_sha256']
    for name,sha in previous['model_files'].items():
        assert digest(model/name)==sha
    return AutoTokenizer.from_pretrained(model,local_files_only=True)


def run(args):
    exact.test()
    forecast=read(FORECAST)
    assert forecast['n']==N and forecast['plan']==digest(PLAN)
    chosen={} if args.public else {t:split(t) for t in TASKS}
    output=dict(plan_sha256=digest(PLAN),forecast_sha256=digest(FORECAST),models={})
    shared={}
    all_signs=[]
    for suffix in ('','_smol'):
        prior=OUT/('fresh_qa'+suffix+'_votes.json')
        pilot=read(prior)
        model=pilot['model']
        predicted=forecast['models'][model]
        assert predicted['votes_sha256']==digest(prior)
        prior_banks={}
        for t in TASKS:
            p=prior_banks[t]=panels(pilot['tasks'][t],PILOT)
            if chosen:
                assert list(p)==[i for i,_,_ in chosen[t][:PILOT]]
            verify_forecast(p,predicted['tasks'][t])
        print(model,'pilot and forecast verified',flush=True)
        if args.pilot:
            continue
        release=OUT/('extra'+suffix+'_votes.json')
        summary=OUT/('extra'+suffix+'.json')
        votes=read(release)
        primary=read(summary)
        previous=read(OUT/('fresh_review'+suffix+'.json'))['raw']
        info=votes['collection']
        assert votes['model']==model and info['model']==pilot['collection']['model']
        for k in ('plan','code','seed','K','cap','temp','top_k','eos','batch'):
            assert info[k]==pilot['collection'][k]
        assert info['followup_code']==digest(CODE)
        assert info['followup_plan']==digest(PLAN)
        assert info['forecast']==digest(FORECAST)
        assert votes['manifest']==digest(SRC/'fresh_qa_sources.json')
        assert votes['normalizer']==previous['squad_metrics_sha256']
        assert set(votes['tasks'])==set(TASKS)
        if 'votes_sha256' in primary:
            assert primary['votes_sha256']==digest(release)
        if not args.public:
            tokenizer=model_tokenizer(args.smol_dir if suffix else args.qwen_dir,previous)
        rec=output['models'][model]=dict(votes_sha256=digest(release),results_sha256=digest(summary),
            pilot_votes_sha256=digest(prior),tasks={})
        for t in TASKS:
            bank=panels(votes['tasks'][t],N)
            assert not set(bank).intersection(prior_banks[t])
            assert shared.setdefault(t,list(bank))==list(bank)
            if chosen:
                items=chosen[t][PILOT:]
                assert [i for i,_,_ in items]==list(bank)
                directory=DATA/'extra'/('smol' if suffix else 'runs')/t
                raw=inspect_files(tokenizer,t,items,directory,info,bank)
            else:
                raw=read(DEST)['models'][model]['tasks'][t]['raw']
            pilot_tokens=sum(c for panel in prior_banks[t].values() for v,g,c,e in panel)
            group,blocks=combine(bank,pilot_tokens)
            counts=raw['counts']
            assert counts['slots']==N*K and counts['prefix_interval_violations']==0
            assert counts['tokens']==group['full_tokens']
            assert counts['strict_invalid']==group['invalid']
            assert counts['strict_positive']==group['positive']
            assert counts['no_eos']==sum(1-e for panel in bank.values() for v,g,c,e in panel)
            main=primary['tasks'][t]
            compare(group,main.get('strict',main))
            signs={}
            for rule in RULES:
                adj=group['methods'][rule]['rmse_pp']
                uncorrected=group['methods'][rule+'_raw']['rmse_pp']
                delta=uncorrected**2-adj**2
                pred=predicted['tasks'][t][rule]
                decisions=dict(pairs=pred['pairs']['adjust'],plugin=pred['plugin']['adjust'],
                               always=True,never=False)
                hits={k:bool(delta!=0 and d==(delta>0)) for k,d in decisions.items()}
                all_signs.append(hits)
                signs[rule]=dict(realized_gain_pp2=delta,correct=hits)
            rec['tasks'][t]=dict(raw=raw,strict=group,blocks=blocks,pilot_tokens=pilot_tokens,signs=signs)
            print(model,t,counts,'strict margin4',group['methods']['veto4'],flush=True)
    if args.pilot:
        return
    assert len(all_signs)==8
    output['correct_signs']={k:sum(d[k] for d in all_signs) for k in all_signs[0]}
    if args.public:
        assert output==read(DEST)
    else:
        DEST.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Verified 192,000 follow-up slots and eight sign forecasts',output['correct_signs'])


if __name__=='__main__':
    assert __debug__
    p=ArgumentParser(description=__doc__)
    p.add_argument('--public',action='store_true',help='Read public vote records and archived receipt totals')
    p.add_argument('--pilot',action='store_true',help='Only verify pilot and forecasts')
    p.add_argument('--qwen-dir',type=Path,default=audit.ROOT/'data/dpo/model')
    p.add_argument('--smol-dir',type=Path)
    args=p.parse_args()
    if not (args.public or args.pilot or args.smol_dir):
        p.error('Supply --smol-dir for the receipt audit')
    run(args)

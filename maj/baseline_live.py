"""Paired online ASC, F2R, grade screen and 32-slot full evaluation.

Guarded invocation via maj.gpu_watch. Every policy makes its own calls to
generate(). Prefix hashes and EOS flags are recorded. No raw text is published.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import random
from time import perf_counter

from .baseline_trace import analyze, encode, event
from .gpu_watch import BASE, idle, now, sample, write
from .live_pilot import MODEL, SEED, setup
from .open_baseline import Engine

JOB=BASE/'baseline'
CAP=512
METHODS=('full','asc95','f2r','combined')
PRIMARY='finished'


def check_idle():
    if (not (JOB/'armed').exists() or (BASE/'STOP').exists() or
        (JOB/'pilot.json').exists() or not idle(sample())):
        raise SystemExit(75)


def digest(ids):
    return sha256(str(ids).encode()).hexdigest()


def stream(engine,tok,draw,gold,eos,method,sync):
    groups,slots={},[]
    def read():
        ids=draw(len(slots))
        slots.append(ids)
        return encode(event(tok,ids,eos,gold),groups,PRIMARY)
    sync()
    start=perf_counter()
    result=engine.run(method,read)
    sync()
    elapsed=perf_counter()-start
    assert len(slots)==result.calls and sum(map(len,slots))==result.tokens
    return dict(observation=asdict(result),seconds=elapsed,slots=slots)


def report(engine,tok,records,eos,gold,old=None):
    full=records['full']['slots']
    grid=analyze(engine,tok,full,eos,gold)
    observations={}
    for mode,r in records.items():
        expected=grid[str(CAP)]['parsers'][PRIMARY]['methods'][mode]
        prefix=r['slots']==full[:len(r['slots'])]
        if prefix and r['observation']!=expected:
            raise AssertionError('on-device/replay mismatch '+mode)
        observations[mode]=dict(**r['observation'],seconds=r['seconds'],prefix_identical=prefix,
                                 digests=[digest(s) for s in r['slots']])
    agreement=None
    if old:
        agreement=sum(digest(ids[:128])==h for ids,h in zip(full,old['full']['digests'],strict=True))
    return dict(live=observations,full_128_hash_matches=agreement,diagnostic=grid)


def main(check):
    if not check:
        check_idle()
    engine=Engine(offline=True)
    tok,items,rev,loader=setup()
    if check:
        eos=[tok.eos_token_id]
        right=tok.encode(r'\boxed{9}',add_special_tokens=False)+eos
        wrong=tok.encode('working 9',add_special_tokens=False)
        for tokens,expected in [(right,3),(wrong,16)]:
            trials={m:stream(engine,tok,lambda i:tokens,9,eos,m,lambda:None) for m in METHODS}
            val=report(engine,tok,trials,eos,9)
            assert val['live']['combined']['calls']==expected
            assert val['live']['asc95']['calls']==(4 if tokens is right else 32)
            assert val['live']['f2r']['calls']==(2 if tokens is right else 32)
        print('Open-source engines, CPU inputs, EOS policy, online calls and replay checks passed.')
        return
    import torch
    check_idle()
    model=loader.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
                                 attn_implementation='sdpa').eval()
    check_idle()
    model.to('cuda:0')
    eos=model.generation_config.eos_token_id
    eos=eos if isinstance(eos,list) else [eos]
    previous=json.loads((BASE/'pilot.json').read_text()) if (BASE/'pilot.json').exists() else {}
    old=previous.get('questions',[None,None]) if previous.get('revision')==rev else [None,None]
    logs=dict(time=now(),model_revision=rev,device=torch.cuda.get_device_name(0),
              torch=str(torch.__version__),seed=SEED,eos=eos,cap=CAP,parser=PRIMARY,
              scope='Serial two-question pipeline test. No latency claim. Diagnostic tables '
                    'replay the logged full sequences and are not independent generations.',
              questions=[])
    with torch.inference_mode():
        for j,item in enumerate(items):
            inputs=item['input'].to('cuda:0')
            mask=torch.ones_like(inputs)
            order=list(range(32))
            random.Random(SEED+j).shuffle(order)
            def draw(i):
                torch.manual_seed(SEED+100*j+order[i])
                ids=model.generate(inputs,attention_mask=mask,max_new_tokens=CAP,
                      do_sample=True,temperature=.8,top_p=.95,top_k=0,repetition_penalty=1.,
                      pad_token_id=tok.pad_token_id,use_cache=True)
                return ids[0,inputs.shape[1]:].tolist()
            if j==0:
                draw(0)
            records={}
            for mode in (METHODS if j==0 else METHODS[::-1]):
                dest=JOB/f'q{j}-{mode}.json'
                key=dict(model=rev,seed=SEED,question=j,method=mode,cap=CAP,parser=PRIMARY,
                         order=order,torch=str(torch.__version__))
                if dest.exists():
                    record=json.loads(dest.read_text())
                    if record['key']!=key:
                        raise ValueError('incompatible prior run')
                else:
                    record=dict(key=key,started=now(),**stream(engine,tok,draw,item['ground_truth'],
                                                              eos,mode,torch.cuda.synchronize))
                    write(dest,record)
                records[mode]=record
                print(j,mode,record['observation'],record['seconds'],flush=True)
            logs['questions'].append(report(engine,tok,records,eos,item['ground_truth'],old[j]))
    logs['ended']=now()
    logs['prefixes_match']=all(v['prefix_identical'] for q in logs['questions'] for v in q['live'].values())
    write(JOB/'pilot.json',logs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)

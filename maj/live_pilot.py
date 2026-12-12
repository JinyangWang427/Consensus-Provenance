"""Pair a real serial 32-slot evaluation with an online grade screen.

The watcher invokes this once while idle. --check verifies CPU inputs and a
synthetic stream, never sends anything to CUDA, and writes no results.
"""
import argparse
from hashlib import sha256
import random
import time

from .gpu_watch import BASE, ROOT, idle, now, sample, write

MODEL = ROOT/'data/dpo/model'
SOURCE = ROOT/'data/maj/raw/gsm/test-00000-of-00005.parquet'
SEED = 917283
LIMIT = 128


def setup():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from downstream.download import WEIGHT, DIGEST, REVISION
    from .data import digest
    from .gsm_data import SHARDS
    if digest(MODEL/WEIGHT)!=DIGEST or digest(SOURCE)!=SHARDS[0][1]:
        raise ValueError('local inputs changed')
    f = pq.ParquetFile(SOURCE)
    items = next(f.iter_batches(batch_size=2,columns=['prompt','ground_truth'])).to_pylist()
    assert len(items)==2 and all(type(r['ground_truth']) is int for r in items)
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    for row in items:
        turns = [{'role':'user','content':row['prompt']+r' Give a brief solution and put the final number in \boxed{}.'}]
        row['input']=tok.apply_chat_template(turns,add_generation_prompt=True,return_tensors='pt')
    return tok,items,REVISION,AutoModelForCausalLM


def measure(mode, draw, gold, synchronize):
    from .gsm_data import parse
    from .score import panel
    from .screen import run
    groups, observed, hashes = {}, [], []
    def read():
        text, token_ids = draw(len(observed))
        key, channel = parse(text)
        label = -1 if key is None else groups.setdefault(key,len(groups))
        event = (label,int(key==gold),len(token_ids))
        observed.append(event)
        hashes.append(sha256(str(token_ids).encode()).hexdigest())
        return event
    synchronize()
    start = time.perf_counter()
    if mode=='full':
        for _ in range(32):
            read()
        target = panel(*zip(*observed),'veto3').target
        result = float(target),32,sum(v[-1] for v in observed),False
    else:
        result = run(read)
    synchronize()
    elapsed = time.perf_counter()-start
    return dict(score=result[0],calls=result[1],tokens=result[2],early=result[3],
                seconds=elapsed,invalid=sum(x[0]<0 for x in observed),
                at_cap=sum(x[2]==LIMIT for x in observed),digests=hashes)


def main(check):
    if not check and (not (BASE/'armed').exists() or (BASE/'STOP').exists()
                      or (BASE/'pilot.json').exists() or not idle(sample())):
        raise SystemExit(75)
    tok,items,rev,loader = setup()
    if check:
        for kind,n in [('full',32),('combined',3)]:
            z = measure(kind,lambda i:(r'\boxed{6}',[1,2]),6,lambda:None)
            assert z['calls']==n and z['score']==1 and z['tokens']==2*n
        print('CPU preflight passed. Verified weights, GSM shard, prompt formatting and both callbacks.')
        return
    import torch
    if not idle(sample()) or (BASE/'STOP').exists() or not (BASE/'armed').exists():
        raise SystemExit(75)
    model = loader.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
                                   attn_implementation='sdpa').eval()
    if not idle(sample()) or not (BASE/'armed').exists() or (BASE/'STOP').exists():
        raise SystemExit(75)
    model.to('cuda:0')
    log = dict(started=now(),model='Qwen2.5-0.5B-Instruct',revision=rev,
               source='GSM8K-Platinum first two questions',seed=SEED,cap=LIMIT,
               device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
               scope='Serial pipeline check only. Excludes warmup and model loading. No general speed claim.',
               questions=[])
    with torch.inference_mode():
        for j,item in enumerate(items):
            inputs = item['input'].to('cuda:0')
            mask = torch.ones_like(inputs)
            order = list(range(32))
            random.Random(SEED+j).shuffle(order)
            def draw(i):
                torch.manual_seed(SEED+100*j+order[i])
                generated=model.generate(inputs,attention_mask=mask,max_new_tokens=LIMIT,
                    do_sample=True,temperature=.8,top_p=.95,top_k=0,repetition_penalty=1.,
                    pad_token_id=tok.pad_token_id,use_cache=True)
                ids=generated[0,inputs.shape[1]:].tolist()
                return tok.decode(ids,skip_special_tokens=True),ids
            if not j:
                draw(0)
            record=dict(index=j,order=order)
            for mode in (('combined','full') if not j else ('full','combined')):
                obs=measure(mode,draw,item['ground_truth'],torch.cuda.synchronize)
                record[mode]=obs
                print(now(),j,mode,obs['calls'],obs['tokens'],obs['seconds'],flush=True)
            prefix=record['combined']['digests']
            record['prefix_identical']=prefix==record['full']['digests'][:len(prefix)]
            log['questions'].append(record)
    log['ended']=now()
    log['reproducible_prefix']=all(v['prefix_identical'] for v in log['questions'])
    log['peak_bytes']=torch.cuda.max_memory_allocated()
    write(BASE/'pilot.json',log)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)

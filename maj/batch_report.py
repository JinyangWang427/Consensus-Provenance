"""Validate generation manifests and replay the fixed policies. No generation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from . import batch_live as live, check_open, gsm_data, price_transfer
from .baseline_trace import encode, PARSERS
from .gpu_watch import BASE, write
from .open_baseline import Engine

METHODS=('full','asc95','asc99','f2r','zero16','truncated','combined')
REVEAL_SEED=193731


def load_batches(folder,manifest,tok,revision,partial):
    import torch
    all_prompts=live.prompts()
    tok.padding_side='left'
    if not partial:
        info=manifest['metadata']
        assert set(manifest['files'])=={f'part-{j:03}.json' for j in range(0,live.N,live.B)}
    parts=[]
    seen=set()
    for j in range(0,live.N,live.B):
        path=folder/f'part-{j:03}.json'
        if partial and not path.exists():
            break
        buf=path.read_bytes()
        if not partial:
            assert sha256(buf).hexdigest()==manifest['files'][path.name]
        item=json.loads(buf)
        k=item['key']
        if not partial:
            assert all(k[key]==v for key,v in info.items())
        assert k['model']==revision and k['params']==live.PARAMS and k['pad']==tok.pad_token_id
        assert k['batch']==live.B and k['k']==live.K and k['seed']==live.SEED
        assert k['draw_seed']==live.SEED+100+j and k['draw_seed'] not in seen
        seen.add(k['draw_seed'])
        selected=all_prompts[j:j+live.B]
        assert [i for i,_ in selected]==k['indices']
        inputs=[tok.apply_chat_template([{'role':'user','content':r['prompt']+
                r' Give a brief solution and put the final number in \boxed{}.'}],
                add_generation_prompt=True,return_tensors='pt')[0] for _,r in selected]
        ref=torch.nn.utils.rnn.pad_sequence(inputs,batch_first=True,padding_value=k['pad'],padding_side='left')
        assert sha256(str(ref.tolist()).encode()).hexdigest()==k['input_digest']
        assert len(item['rows'])==live.B*live.K and item['seconds']>0
        assert max(map(len,item['rows']))==item['padded_steps']
        for row in item['rows']:
            assert live.trim(row,k['eos'],k['pad'])==row
        parts.append(item)
    assert parts and (partial or len(parts)*live.B==live.N)
    return parts,all_prompts[:len(parts)*live.B]


def analyze(arrays,engine):
    n=len(arrays[0])
    d=price_transfer.extract(*arrays)
    rows={}
    rng=np.random.default_rng(REVEAL_SEED)
    for name in METHODS:
        policy='raw' if name in ('full','f2r','asc95','asc99') else 'pooled'
        rows[name]=price_transfer.metric(d,{} if name=='full' else {name:1.},policy,size=n)
    reasons={name:Counter() for name in METHODS}
    billed=Counter()
    for panel in zip(*arrays):
        stream=list(zip(*(a.tolist() for a in panel)))
        rng.shuffle(stream)
        for key in METHODS:
            method='zeros' if key=='zero16' else key
            z=check_open.check(engine,method,stream,rng)
            reasons[key][z.reason]+=1
            billed[key]+=z.tokens
    assert billed['full']==int(d.t.sum())
    return dict(full_pct=100*float(d.y.mean()),invalid=int((arrays[0]<0).sum()),
                positive=int(arrays[1].sum()),expected=rows,
                example_order=dict(paths=reasons,billed_tokens=dict(billed)))


def report(folder,partial=False):
    tok,_,rev,_=live.setup()
    engine=Engine(offline=True)
    manifest={} if partial else json.loads((folder/'pilot.json').read_text())
    batches,items=load_batches(folder,manifest,tok,rev,partial)
    data={p:[] for p in PARSERS}
    sizes=[]; duplicates=unfinished=changed=0
    for i,(_,item) in enumerate(items):
        batch=batches[i//live.B]
        eos=batch['key']['eos']
        j=(i%live.B)*live.K
        seqs=batch['rows'][j:j+live.K]
        duplicates+=live.K-len(set(map(tuple,seqs)))
        events=[]
        for ids in seqs:
            text=tok.decode(ids,skip_special_tokens=True)
            num,channel=gsm_data.parse_currency_fixed(text)
            changed+=int((num,channel)!=gsm_data.parse(text))
            sizes.append(len(ids))
            finished=ids[-1] in eos
            unfinished+=int(not finished)
            events.append(dict(value=num,channel=channel,grade=int(num==item['ground_truth']),
                               eos=finished,tokens=len(ids)))
        for mode in PARSERS:
            groups={}
            data[mode].append([encode(v,groups,mode) for v in events])
    results={mode:analyze(tuple(np.array(rows,dtype=int).transpose(2,0,1)[i].astype(dtype)
                                for i,dtype in enumerate((int,bool,int))),engine)
             for mode,rows in data.items()}
    for row in results.values():
        shift=row['full_pct']-results['finished']['full_pct']
        row['target_shift_pp']=shift
        for m in row['expected'].values():
            m['vs_finished_rmse_pp']=float(np.sqrt(max(0.,m['rmse_pp']**2-m['bias_pp']**2)
                                                   +(shift+m['bias_pp'])**2))
    return dict(scope='Full batch generation only. Policy costs are random-order replay. '
                'Times include model.generate after placement, no model initialization or offline scoring.',
                incomplete=partial,model_revision=rev,device=batches[0]['key']['device'],
                sample_size=len(items),reveal_seed=REVEAL_SEED,
                manifest_sha256=None if partial else gsm_data.digest(folder/'pilot.json'),
                full_generated=len(sizes),full_tokens=sum(sizes),eos_missing=unfinished,
                corrected_currency=changed,duplicate_id_sequences=duplicates,
                full_padded_positions=sum(r['padded_steps']*len(r['rows']) for r in batches),
                generate_seconds=sum(r['seconds'] for r in batches),parsers=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=live.JOB)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true',help='Incomplete run for debugging only')
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    while args.wait and not (args.folder/'pilot.json').exists():
        if any(p.exists() for p in [BASE/'STOP',args.folder/'STOP',args.folder/'failure.json']):
            raise SystemExit('generation stopped')
        time.sleep(20)
    val=report(args.folder,args.partial)
    dest=args.out or args.folder/('partial.json' if args.partial else 'report.json')
    write(dest,val)
    print(val['sample_size'],val['device'],val['parsers']['finished'])

"""Fit LoRA policies with DPO. No held-out votes are read here."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from features import Adapter,backbone,cache,logps,read,text_identity,padded,sequences,tokens_to_pairs
from download import REVISION

ARMS=['full','random','symmetric','qwen','sky','wide','soft','match_qwen','match_sky']


def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def selected(rows,arm,seed):
    if arm.startswith('match_'):
        count=len(selected(rows,arm.removeprefix('match_'),seed))
        wide=selected(rows,'wide',seed)
        pool=[i for i,r in enumerate(rows) if r['k'] in (2,3)]
        # Independent priorities are essential after conditioning on the guided count.
        priority=lambda i:digest(['matched-control-v2',seed,rows[i]['item']])
        return sorted(wide+sorted(pool,key=priority)[:count-len(wide)])
    if arm=='random':
        n=len(selected(rows,'symmetric',seed))
        return sorted(random.Random(81377+seed).sample(range(len(rows)),n))
    def keep(r):
        if arm in ('full','soft') or r['k'] not in (2,3):
            return True
        if arm=='wide':
            return False
        prob=.4 if arm=='symmetric' else .8*(r[arm] if r['k']==3 else 1-r[arm])
        return r['coin']<prob
    return [i for i,r in enumerate(rows) if keep(r)]


def schedule(rows,arm,seed,steps,batch):
    candidates=selected(rows,arm,seed)
    rng=random.Random(seed+382094)
    draws=[]
    if not candidates:
        raise ValueError('No train pairs left')
    while len(draws)<steps*batch:
        order=list(range(len(rows)))
        rng.shuffle(order)
        mask=set(candidates)
        draws.extend(i for i in order if i in mask)
    draws=draws[:steps*batch]
    return [draws[i:i+batch] for i in range(0,len(draws),batch)],{
        'candidates':len(candidates),'unique':len(set(draws)),'draws':len(draws),
        'training_prompts':len({rows[i]['group'] for i in draws}),
        'narrow_draws':sum(rows[i]['k'] in (2,3) for i in draws),
        'ordered_draws_sha256':digest([rows[i]['item'] for i in draws])}


def target(rows,arm,idx):
    return [rows[i]['k']/5 if arm=='soft' else float(rows[i]['k']>=3) for i in idx]


def dpo(logp,ref,q):
    v=.1*((logp[:,1]-ref[:,1])-(logp[:,0]-ref[:,0]))
    return (q*F.softplus(-v)+(1-q)*F.softplus(v)).mean()


def rate(step,n,peak):
    if step<=5:
        return peak*step/5
    return peak*(.55+.45*math.cos(math.pi*(step-5)/(n-5)))


@torch.no_grad()
def score(model,adapter,table):
    pred=[]
    for i in range(0,len(table.rows),24):
        ids=list(range(i,min(len(table.rows),i+24)))
        logp,_=logps(model,adapter,table.batch(ids))
        pred.append(logp)
    return torch.cat(pred)


def write_preds(out,stem,seed,arm,rows,policy,reference):
    records=[]
    for r,p,b in zip(rows,policy.tolist(),reference.tolist(),strict=True):
        records.append(dict(item=r['item'],group=r['group'],seed=seed,arm=arm,policy=p[1]-p[0],
                            reference=b[1]-b[0],a_logp=p[0],b_logp=p[1],a_ref=b[0],b_ref=b[1]))
    filename=out/(stem+'.pred.jsonl')
    tmp=filename.with_suffix('.pending')
    tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
    tmp.replace(filename)


@torch.no_grad()
def direct_check(model,tok,adapter,table):
    # Attach the same update to a full language-model forward pass on training data.
    pairs,_=sequences(tok,table.rows[:3])
    x,take,y,lens=padded([s for pair in pairs for s in pair],tok.pad_token_id)
    mod=model.model.layers[-1]
    store={}
    def capture(module,inputs):
        store['x']=inputs[0]
    def add(module,inputs,out):
        return adapter(store.pop('x'),out)
    h1=mod.mlp.down_proj.register_forward_pre_hook(capture)
    h2=mod.register_forward_hook(add)
    try:
        z=model.model(input_ids=x,use_cache=False).last_hidden_state.flatten(0,1).index_select(0,take)
        lp=-F.cross_entropy(model.lm_head(z).float(),y,reduction='none')
        actual=tokens_to_pairs(lp,torch.tensor(lens,device='cuda'))
    finally:
        h1.remove()
        h2.remove()
    expected,_=logps(model,adapter,table.batch([0,1,2]))
    return float((expected-actual).abs().max())


def fit(model,tok,rows,train,tests,args,seed,arm):
    stem=f'{arm}_{seed}'
    start=time.monotonic()
    torch.manual_seed(seed)
    adapter=Adapter(model).cuda()
    optim=torch.optim.AdamW(adapter.parameters(),lr=args.lr,weight_decay=.01)
    batches,summary=schedule(rows,arm,seed,args.steps,args.batch)
    losses=[]
    norm=[]
    ntok=0
    for step,ids in enumerate(batches,1):
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]['lr']=rate(step,args.steps,args.lr)
        batch=train.batch(ids)
        ntok+=batch[2].numel()
        logp,ref=logps(model,adapter,batch)
        if step==1:
            gap=float((logp.detach()-ref).abs().max())
            if gap>1e-3:
                raise ValueError(f'Initial reference mismatch {gap}')
        q=torch.tensor(target(rows,arm,ids),device='cuda')
        loss=dpo(logp,ref,q)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
        norm.append(float(grad))
        if step in (1,5,args.steps):
            print(stem,step,'loss',round(losses[-1],6),'grad',round(norm[-1],5),
                  's',round(time.monotonic()-start,2),flush=True)
    if max(norm)==0 or adapter.b.weight.detach().norm()==0:
        raise ValueError('Adapter did not train')
    torch.cuda.synchronize()
    summary.update(seed=seed,arm=arm,steps=args.steps,batch=args.batch,
                   beta=.1,lr_peak=args.lr,answer_tokens=ntok,init_abs_gap=gap,
                   train_seconds=time.monotonic()-start,losses=losses,grad_norms=norm,
                   rank=16,alpha=32,parameters=sum(p.numel() for p in adapter.parameters()),
                   module='last block residual, update from MLP down projection input',
                   model_revision=REVISION)
    if arm==args.arms[0]:
        summary['direct_check_max_logp_gap']=direct_check(model,tok,adapter,train)
        if summary['direct_check_max_logp_gap']>0.01:
            raise ValueError('Cached and full forward scores differ')
    save_file(adapter.state_dict(),args.out/(stem+'.safetensors'),metadata={'base':REVISION})
    for name,table in tests.items():
        policy=score(model,adapter,table)
        write_preds(args.out/name,stem,seed,arm,table.rows,policy,table.refs)
    summary['total_seconds']=time.monotonic()-start
    summary['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
    (args.out/(stem+'.json')).write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    print('done',stem,round(summary['total_seconds'],2),'s',flush=True)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('An accelerator is needed for this run')
    torch.set_num_threads(2)
    tok,model=backbone(args.model)
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    n=64 if args.smoke else None
    initial=read(args.data/f'train_{args.seeds[0]}.jsonl')[:n]
    train=cache(model,tok,initial,'train')
    tests={}
    for name,path in [('main',args.data),('extra',args.data/'extra')]:
        if name=='extra' and not args.extra:
            continue
        (args.out/name).mkdir(exist_ok=True)
        test=read(path/'test.jsonl')[:n]
        if {r['group'] for r in initial}&{r['group'] for r in test}:
            raise ValueError('Train/test overlap')
        tests[name]=cache(model,tok,test,name)
    meta={'train':train.meta,**{k:v.meta for k,v in tests.items()},'device':torch.cuda.get_device_name(),
          'torch':str(torch.__version__),'revision':REVISION,'smoke':args.smoke}
    (args.out/'features.json').write_text(json.dumps(meta,indent=2)+'\n')
    for seed in args.seeds:
        rows=read(args.data/f'train_{seed}.jsonl')[:n]
        if text_identity(rows)!=text_identity(initial):
            raise ValueError('Seed misalignment')
        for arm in args.arms:
            fit(model,tok,rows,train,tests,args,seed,arm)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,default=Path('data/dpo/model'))
    p.add_argument('--seeds',type=int,nargs='+',default=[17,43,89])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--steps',type=int,default=68)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--extra',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run(args)

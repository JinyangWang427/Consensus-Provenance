"""Evaluate fixed logit derivatives without accessing human vote directions.

For each adapter at B=0 the derivative wrt A is zero. Backpropagate the sum
of logit contrasts once, then form per-pair outer products at the Q/V outputs.
The same backward signal serves all seeds, since B=0 in every layer.
"""
import argparse
import json
from pathlib import Path
import time

import torch
import numpy as np
from torch.nn import functional as F

from all_layers import attach,pair_lp
from features import read,backbone,sequences,text_identity
from download import REVISION

SEEDS=(17,43,89)


def gram(tok, model, test):
    pairs,cut=sequences(tok,test)
    if cut:
        raise ValueError('Unexpected validation truncation')
    t=time.monotonic()
    mods=attach(model)
    features={k:[] for k in mods}
    for seed in SEEDS:
        torch.manual_seed(seed)
        for name,m in mods.items():
            m.reset()
            features[name].append(m.a.detach().bfloat16().clone())
    w={k:torch.cat(v,dim=0) for k,v in features.items()}
    handle=[]
    parts={}
    def make(name):
        def hook(mod,inputs,y):
            x=F.linear(inputs[0].detach(),w[name])
            def backward(g):
                # Two completions share one prompt. Sum the signed token products of both.
                b=x.shape[0]//2
                dy=g.detach().view(b,-1,g.shape[-1]).float()
                dx=x.view(b,-1,x.shape[-1]).float()
                z=torch.bmm(dy.transpose(1,2),dx)*2
                parts[name]=z.view(b,z.shape[1],len(SEEDS),-1).permute(2,0,1,3).flatten(2)
            y.register_hook(backward)
        return hook
    for name,m in mods.items():
        handle.append(m.register_forward_hook(make(name)))
    dim=sum(m.b.numel() for m in mods.values())
    jac=torch.empty((len(SEEDS),len(pairs),dim),device='cuda',dtype=torch.float32)
    checks=[]
    for start in range(0,len(pairs),12):
        model.zero_grad(set_to_none=True)
        ids=list(range(start,min(len(pairs),start+12)))
        lp,_,_=pair_lp(model,tok,pairs,ids)
        # Scale after the backward pass to avoid rounding beta in bfloat16.
        (lp[:,1]-lp[:,0]).sum().backward()
        if set(parts)!=set(mods):
            raise AssertionError('Missing module gradients')
        j=torch.cat([parts[k] for k in mods],dim=-1)
        parts.clear()
        jac[:,start:start+len(ids)]=j*.1
        if start%120==0 or start+len(ids)==len(pairs):
            actual=torch.cat([m.b.grad.flatten() for m in mods.values()])
            summed=j[-1].sum(0)
            rel=float((actual-summed).norm()/actual.norm())
            cos=float(F.cosine_similarity(actual,summed,dim=0))
            if not(rel<.02 and cos>.999):
                raise ArithmeticError(f'Jacobian mismatch {rel=} {cos=}')
            checks.append([start,rel,cos])
            print('checked',start,round(rel,6),round(cos,6),round(time.monotonic()-t,1),'s',flush=True)
    for h in handle:
        h.remove()
    # A single loss, keeping the original padding. Check non-leading rows too.
    individual=[]
    for si,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        for m in mods.values():
            m.reset()
        for index in (0,125,834):
            model.zero_grad(set_to_none=True)
            first=index//12*12
            lp,_,_=pair_lp(model,tok,pairs,list(range(first,min(first+12,len(pairs)))))
            (lp[index-first,1]-lp[index-first,0]).backward()
            actual=torch.cat([m.b.grad.flatten() for m in mods.values()])*.1
            if any(m.a.grad is not None and torch.count_nonzero(m.a.grad) for m in mods.values()):
                raise ArithmeticError('Expected zero A gradient')
            pred=jac[si,index]
            rel=float((actual-pred).norm()/actual.norm())
            cos=float(F.cosine_similarity(actual,pred,dim=0))
            if not(rel<.02 and cos>.999):
                raise ArithmeticError(f'Jacobian mismatch {seed=} {index=} {rel=} {cos=}')
            individual.append([seed,index,rel,cos])
    # Shared summaries make some signed pair contrasts linearly dependent.
    # Form Gram matrices on CPU in double precision to resolve the null space.
    g=np.zeros((len(SEEDS),len(pairs),len(pairs)),dtype=np.float64)
    for s,rows in enumerate(jac):
        features=rows.cpu().numpy().astype(np.float64)
        g[s]=features @ features.T
        del features
    if np.min(np.linalg.eigvalsh(g)) < -1e-10*np.max(g):
        raise ArithmeticError('Indefinite double-precision Gram')
    if not np.isfinite(g).all() or np.any(g.diagonal(axis1=1,axis2=2)<=0):
        raise ValueError('Bad Gram entries')
    return g, {'model_revision':REVISION,'seeds':SEEDS,'beta':.1,'pairs':len(test),'nonzero_columns':dim,
               'layers':24,'rank':8,'zero_A_gradients':True,'gram':'CPU float64',
               'checks_start_relative_error_cosine':checks,'evaluation_seconds':time.monotonic()-t,
               'per_example_seed_index_relative_error_cosine':individual,
               'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),
               'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'text_identity':text_identity(test)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    tokenizer,net=backbone(args.data/'model')
    rows=read(args.data/'test.jsonl')
    G,meta=gram(tokenizer,net,rows)
    ids=np.array([r['item'] for r in rows])
    upper=np.triu_indices(len(rows))
    np.savez_compressed(args.out,items=ids,upper=G[:,upper[0],upper[1]],meta=json.dumps(meta))
    print('saved',args.out,meta,flush=True)

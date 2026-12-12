"""All-layer Q/V LoRA replication of the primary DPO contrast on the same card."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from features import backbone,padded,read,sequences,text_identity,tokens_to_pairs
from train import REVISION,dpo,rate,schedule,target,write_preds


class LoRA(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__()
        self.base=base
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device='cuda'))
        nn.init.kaiming_uniform_(self.a,a=5**.5)
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device='cuda'))
        self.active=True

    def forward(self,x):
        h=self.base(x)
        if not self.active:
            return h
        return h+2*F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))

    def reset(self):
        nn.init.kaiming_uniform_(self.a,a=5**.5)
        nn.init.zeros_(self.b)


def attach(model):
    adapters={}
    for i,layer in enumerate(model.model.layers):
        for key in ('q_proj','v_proj'):
            mod=LoRA(getattr(layer.self_attn,key))
            setattr(layer.self_attn,key,mod)
            adapters[f'{i}.{key}']=mod
    return adapters


def params(adapters):
    return {f'{name}.{k}':getattr(v,k) for name,v in adapters.items() for k in ('a','b')}


def pair_lp(model,tok,data,ids):
    collated=[seq for i in ids for seq in data[i]]
    x,take,y,lens=padded(collated,tok.pad_token_id)
    h=model.model(input_ids=x,use_cache=False).last_hidden_state
    z=h.flatten(0,1).index_select(0,take)
    prob=-F.cross_entropy(model.lm_head(z).float(),y,reduction='none')
    return tokens_to_pairs(prob,torch.tensor(lens,device='cuda')),len(y),x.numel()


@torch.no_grad()
def predict(model,tok,data):
    order=sorted(range(len(data)),key=lambda i:max(len(x) for x,_ in data[i]))
    scores=torch.zeros(len(order),2,device='cuda')
    for start in range(0,len(order),12):
        ids=order[start:start+12]
        scores[ids]=pair_lp(model,tok,data,ids)[0]
    return scores


def run(args):
    torch.set_num_threads(2)
    t=time.monotonic()
    tok,model=backbone(args.model)
    out=args.out
    (out/'main').mkdir(exist_ok=True,parents=True)
    rows=read(args.data/f'train_{args.seeds[0]}.jsonl')
    test=read(args.data/'test.jsonl')
    if {r['group'] for r in rows}&{r['group'] for r in test}:
        raise ValueError('Train/test overlap')
    train,train_cut=sequences(tok,rows)
    pairs,test_cut=sequences(tok,test)
    assert not train_cut and not test_cut
    train_ref=predict(model,tok,train)
    test_ref=predict(model,tok,pairs)
    print('reference complete',round(time.monotonic()-t,1),flush=True)
    meta={'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'revision':REVISION,
          'train':{'count':len(train),'text_identity':text_identity(rows)},
          'main':{'count':len(pairs),'text_identity':text_identity(test)},
          'prepare_seconds':time.monotonic()-t}
    (out/'features.json').write_text(json.dumps(meta,indent=2)+'\n')
    adapters=attach(model)
    weights=params(adapters)
    assert len(weights)==96
    for seed in args.seeds:
        source=read(args.data/f'train_{seed}.jsonl')
        if text_identity(source)!=text_identity(rows):
            raise ValueError('Seed misalignment')
        for arm in args.arms:
            stem=f'{arm}_{seed}'
            if (out/(stem+'.json')).is_file():
                raise FileExistsError(f'{stem} already trained')
            started=time.monotonic()
            torch.manual_seed(seed)
            for mod in adapters.values():
                mod.reset()
            optim=torch.optim.AdamW(list(weights.values()),lr=.00005,weight_decay=.01)
            losses,norm=[],[]
            answer_tokens=tokens=0
            batches,summary=schedule(source,arm,seed,68,16)
            for step,ids in enumerate(batches,1):
                optim.zero_grad(set_to_none=True)
                optim.param_groups[0]['lr']=rate(step,68,.00005)
                lp,n,nall=pair_lp(model,tok,train,ids)
                answer_tokens+=n
                tokens+=nall
                ref=train_ref[ids]
                if step==1:
                    gap=float((lp.detach()-ref).abs().max())
                    if gap>.01:
                        raise ValueError(f'Initial reference difference {gap}')
                q=torch.tensor(target(source,arm,ids),device='cuda')
                loss=dpo(lp,ref,q)
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(weights.values(),1.,error_if_nonfinite=True)
                optim.step()
                losses.append(float(loss.detach()))
                norm.append(float(g))
                if step in (1,10,34,68):
                    print(stem,step,losses[-1],norm[-1],round(time.monotonic()-started,1),'s',flush=True)
            if not all(float(mod.b.detach().norm())>0 for mod in adapters.values()):
                raise AssertionError('At least one projection did not train')
            summary.update(seed=seed,arm=arm,batch=16,steps=68,beta=.1,lr_peak=.00005,
                           rank=8,alpha=16,answer_tokens=answer_tokens,padded_tokens=tokens,
                           losses=losses,grad_norms=norm,init_abs_gap=gap,
                           parameters=sum(p.numel() for p in weights.values()),
                           module='all 24 layers, q_proj and v_proj',model_revision=REVISION,
                           train_seconds=time.monotonic()-started)
            save_file(weights,out/(stem+'.safetensors'),metadata={'base':REVISION})
            policy=predict(model,tok,pairs)
            write_preds(out/'main',stem,seed,arm,test,policy,test_ref)
            summary['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
            summary['total_seconds']=time.monotonic()-started
            (out/(stem+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
            print('done',stem,round(summary['total_seconds'],2),'s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,default=Path('data/dpo/model'))
    p.add_argument('--seeds',nargs='+',type=int,default=[17,43,89])
    p.add_argument('--arms',nargs='+',default=['random','symmetric','full'])
    run(p.parse_args())

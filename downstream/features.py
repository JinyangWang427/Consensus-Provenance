"""Frozen Qwen2 activations at all answer prediction positions, including EOS."""
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from download import DIGEST, WEIGHT


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def text_identity(rows):
    return hashlib.sha256(json.dumps([[r[k] for k in ('item','group','prompt','a','b')]
                                      for r in rows],ensure_ascii=False).encode()).hexdigest()


def backbone(path):
    with (path/WEIGHT).open('rb') as file:
        if hashlib.file_digest(file,'sha256').hexdigest()!=DIGEST:
            raise ValueError('Unexpected frozen checkpoint')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,
                 attn_implementation='sdpa',local_files_only=True).to('cuda').requires_grad_(False).eval()
    if model.config.model_type!='qwen2' or model.config.attention_dropout!=0:
        raise ValueError('This pilot expects Qwen2 with zero dropout')
    return tok,model


def sequences(tok, rows):
    # Keep the instruction and both ends of very long articles. Never truncate answers.
    result=[]
    truncated=0
    for r in rows:
        prefix=tok.apply_chat_template([{'role':'user','content':r['prompt']}],
                                       tokenize=True,add_generation_prompt=True)
        if len(prefix)>1536:
            prefix=prefix[:1152]+prefix[-384:]
            truncated+=1
        pair=[]
        for key in ('a','b'):
            answer=tok.encode(r[key],add_special_tokens=False)+[tok.eos_token_id]
            pair.append((prefix+answer,len(prefix)))
        result.append(pair)
    print('tokenized',len(rows),'pairs, prompts shortened:',truncated,flush=True)
    return result,truncated


def padded(batch,pad):
    # No padding mask is required for causal attention with right padding.
    # Read out only the hidden states predicting answer tokens.
    width=max(len(x)-1 for x,_ in batch)
    x=torch.full((len(batch),width),pad,dtype=torch.long)
    positions=[]
    targets=[]
    lengths=[]
    for i,(ids,start) in enumerate(batch):
        x[i,:len(ids)-1]=torch.tensor(ids[:-1])
        positions.extend(range(i*width+start-1,i*width+len(ids)-1))
        targets.extend(ids[start:])
        lengths.append(len(ids)-start)
    return (x.cuda(),torch.tensor(positions,device='cuda'),torch.tensor(targets,device='cuda'),lengths)


def tokens_to_pairs(values,lengths):
    # Avoid atomic floating-point accumulation and preserve within-answer sums.
    idx=torch.arange(len(lengths),device=values.device).repeat_interleave(lengths,output_size=len(values))
    sums=torch.zeros(len(lengths),device=values.device,dtype=torch.float64)
    return sums.index_add_(0,idx,values.double()).reshape(-1,2).float()


@torch.no_grad()
def cache(model,tok,rows,name):
    pairs,truncated=sequences(tok,rows)
    block=model.model.layers[-1]
    saved={}
    def hook(key):
        def collect(mod,inputs):
            saved[key]=inputs[0]
        return collect
    handles=[block.mlp.down_proj.register_forward_pre_hook(hook('feature')),
             model.model.norm.register_forward_pre_hook(hook('resid'))]
    start=time.monotonic()
    vectors=[None]*len(rows)
    order=sorted(range(len(rows)),key=lambda i:max(len(ids) for ids,_ in pairs[i]))
    counts=0
    try:
        for i in range(0,len(order),12):
            indices=order[i:i+12]
            x,take,target,sizes=padded([seq for j in indices for seq in pairs[j]],tok.pad_token_id)
            out=model.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
            def pick(t):
                return t.flatten(0,1).index_select(0,take)
            feat=pick(saved.pop('feature'))
            res=pick(saved.pop('resid'))
            z=pick(out)
            if i==0:
                torch.testing.assert_close(model.model.norm(res),z,rtol=0,atol=0)
            logits=model.lm_head(z)
            ref=-F.cross_entropy(logits.float(),target,reduction='none')
            del logits,out
            pos=0
            for j,(a,b) in enumerate(zip(sizes[::2],sizes[1::2])):
                s=slice(pos,pos+a+b)
                vectors[indices[j]]=(feat[s],res[s],target[s],ref[s],(a,b))
                pos+=a+b
            counts+=x.numel()
            if i%480==0:
                torch.cuda.synchronize()
                print(name,i,len(rows),round(time.monotonic()-start,2),'s',flush=True)
    finally:
        for h in handles:
            h.remove()
    vals=[torch.cat(v,dim=0) for v in list(zip(*vectors))[:4]]
    lengths=torch.tensor([v[4] for v in vectors],device='cuda').flatten()
    refs=tokens_to_pairs(vals.pop(),lengths)
    torch.cuda.synchronize()
    meta={'count':len(rows),'prompt_truncations':truncated,'elapsed':time.monotonic()-start,
          'padded_tokens':counts,'answer_tokens':int(lengths.sum()),'text_identity':text_identity(rows)}
    print('cached',name,meta,flush=True)
    return Table(rows,vals,lengths,refs,meta)


class Table:
    def __init__(self,rows,vals,lengths,refs,meta):
        self.rows=rows
        self.values=vals
        self.refs=refs
        self.meta=meta
        self.lengths=lengths.reshape(-1,2).cpu()
        self.ends=self.lengths.sum(1).cumsum(0).tolist()
        self.starts=[0]+self.ends[:-1]

    def batch(self,indices):
        take=torch.cat([torch.arange(self.starts[i],self.ends[i]) for i in indices]).cuda()
        return (*[v.index_select(0,take) for v in self.values],
                self.lengths[indices].flatten().cuda(),self.refs[indices])


class Adapter(nn.Module):
    def __init__(self,model,rank=16):
        super().__init__()
        mod=model.model.layers[-1].mlp.down_proj
        self.a=nn.Linear(mod.in_features,rank,bias=False)
        self.b=nn.Linear(rank,mod.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
        self.scale=2.

    def forward(self,feature,resid):
        return (resid.float()+self.scale*self.b(self.a(feature.float()))).to(resid.dtype)



def logps(model,adapter,batch):
    x,res,y,lens,ref=batch
    h=model.model.norm(adapter(x,res))
    logits=model.lm_head(h)
    scores=-F.cross_entropy(logits.float(),y,reduction='none')
    return tokens_to_pairs(scores,lens),ref

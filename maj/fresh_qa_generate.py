"""Collect unfiltered, short answer pools. Run from root. Protocol in fresh_qa_protocol.md."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from . import data, gpu_watch

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'data/fresh'
MODEL=ROOT/'data/dpo/model'
TASKS=('nq','obqa','squad')
PLAN=ROOT/'maj/fresh_qa_protocol.md'
SOURCES=ROOT/'maj/fresh_qa_sources.json'
SEED,K,CAP,N=926151,32,16,500

def hashstr(s):
    return sha256(s.encode()).hexdigest()

def prompts(task,cache,offline=True):
    import pyarrow.parquet as pq
    meta=json.loads(SOURCES.read_text())[task]
    path,_=data.fetch(cache/(task+'.parquet'),meta['url'],meta['bytes'],meta['sha256'],offline)
    tab=pq.read_table(path,use_threads=False)
    bank=[]
    for i,row in enumerate(tab.to_pylist()):
        if task=='obqa':
            q=row['question_stem']
            c=row['choices']
            assert set(c['label'])==set('ABCD')
            choices='\n'.join(k+'. '+v for k,v in zip(c['label'],c['text'],strict=True))
            text=q+'\n'+choices+'\nSelect the best answer. Reply with only the capital letter A, B, C, or D.'
            gold=[row['answerKey']]
        elif task=='squad':
            q=row['question']
            text='Passage: '+row['context']+'\nQuestion: '+q+'\nReply with only the shortest answer span copied from the passage.'
            gold=row['answers']['text']
        else:
            q=row['question']
            text='Question: '+q+'\nReply with the short answer only, without explanation.'
            gold=row['answer']
        norm=' '.join(q.casefold().split())
        assert norm and gold
        bank.append((hashstr(q),i,norm,hashstr(row.get('context',str(i))),text,gold))
    contexts=set()
    seen=set()
    out=[]
    for _,i,key,ctx,prompt,answers in sorted(bank):
        if task!='obqa' and (key in seen or ctx in contexts):
            continue
        contexts.add(ctx)
        seen.add(key)
        out.append((i,prompt,answers))
        if len(out)==N:
            break
    assert len(out)==N
    return out

def packed(tok,rows):
    texts=[tok.apply_chat_template([dict(role='user',content=x[1])],add_generation_prompt=True,
                                    tokenize=False) for x in rows]
    batch=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
    for ids,mask,txt in zip(batch.input_ids,batch.attention_mask,texts,strict=True):
        assert ids[mask.bool()].tolist()==tok.encode(txt,add_special_tokens=False)
    return batch

def uniforms(task,items):
    # Distinct, deterministic (row, slot, step) coordinates. Index is the source row.
    return np.vstack([np.random.default_rng([SEED,TASKS.index(task),i]).random((K,CAP)) for i in items])

def sample(logits,u):
    v,ids=logits.float().topk(20,dim=-1)
    x=v.cpu().numpy().astype(float)
    x=np.exp((x-x[:,:1])/.8)
    sc=np.cumsum(x,axis=1)
    pos=(sc<u[:,None]*sc[:,[-1]]).sum(1)
    return ids.cpu().numpy()[np.arange(len(pos)),pos]

def generate(model,tok,batch,u):
    """Ordinary Transformers forward, sharing the padded KV cache only for prefill."""
    import torch
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    mask=batch.attention_mask
    pos=mask.cumsum(dim=1)-1
    pos.masked_fill_(mask==0,1)
    p=model(**batch,position_ids=pos,use_cache=True,logits_to_keep=1)
    logits=p.logits[:,-1].repeat_interleave(K,0)
    kv=p.past_key_values
    kv.batch_repeat_interleave(K)
    lengths=mask.sum(1).repeat_interleave(K)
    mask=mask.repeat_interleave(K,0)
    active=np.arange(len(u))
    rows=[[] for _ in range(len(u))]
    for j in range(CAP):
        draws=sample(logits,u[active,j])
        for i,t in zip(active,draws,strict=True):
            rows[i].append(int(t))
        keep=np.flatnonzero(~np.isin(draws,eos))
        if len(keep)==0 or j==CAP-1:
            break
        if len(keep)<len(active):
            valid=torch.as_tensor(keep,device=model.device)
            kv.batch_select_indices(valid)
            mask=mask.index_select(0,valid)
            lengths=lengths.index_select(0,valid)
        active=active[keep]
        current=torch.as_tensor(draws[keep],device=model.device).view(-1,1)
        mask=torch.cat((mask,torch.ones_like(current)),dim=1)
        p=model(input_ids=current,attention_mask=mask,position_ids=(lengths+j).view(-1,1),
                past_key_values=kv,use_cache=True,logits_to_keep=1)
        logits=p.logits[:,-1]
        kv=p.past_key_values
    for x in rows:
        assert x and (len(x)==CAP or x[-1] in eos) and not set(x[:-1]).intersection(eos)
    return rows

def main(args):
    from downstream.download import DIGEST,WEIGHT,REVISION
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert data.digest(MODEL/WEIGHT)==DIGEST
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left')
    assert tok.padding_side=='left'
    pools={t:prompts(t,args.data,args.offline) for t in args.task}
    print('data checked',list(pools),flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',
                                               local_files_only=True).eval()
    if args.device=='cuda:0':
        guard=gpu_watch.lock(gpu_watch.SHARED)
        sample0=gpu_watch.sample()
        if not gpu_watch.idle(sample0):
            raise SystemExit('device not idle')
    model.to(args.device)
    print('model on',model.device,flush=True)
    info=dict(model=REVISION,torch=torch.__version__,transformers=transformers.__version__,
        eos=model.generation_config.eos_token_id,device=args.device,plan=data.digest(PLAN),
        code=data.digest(Path(__file__)),seed=SEED,K=K,cap=CAP,top_k=20,temp=.8,batch=args.batch)
    with torch.inference_mode():
        for task,rows in pools.items():
            dest=args.data/'runs'/task
            dest.mkdir(exist_ok=True,parents=True)
            # Only the prompt length affects batching. Retain every assigned question.
            lengths=[len(tok.encode(r[1])) for r in rows]
            ordered=[rows[j] for j in np.argsort(lengths,kind='stable')]
            t0=time.perf_counter()
            for start in range(0,N,args.batch):
                cur=ordered[start:start+args.batch]
                key=dict(info=info,indices=[r[0] for r in cur],prompt_hash=[hashstr(r[1]) for r in cur])
                out=dest/f'{start:03d}.json'
                if out.exists():
                    if json.loads(out.read_text())['key']!=key:
                        raise ValueError('resume mismatch')
                    continue
                if (args.data/'STOP').exists():
                    return
                if args.device=='cuda:0' and start%(5*args.batch)==0:
                    try:
                        state=gpu_watch.sample()
                        if state['compute_processes']>1:
                            raise SystemExit('yielding device to other users')
                    except gpu_watch.subprocess.TimeoutExpired:
                        print('transient telemetry timeout',flush=True)
                batch=packed(tok,cur).to(args.device)
                draws=uniforms(task,key['indices'])
                t1=time.perf_counter()
                gen=generate(model,tok,batch,draws)
                assert len(gen)==len(cur)*K
                receipt=dict(key=key,tokens=gen,seconds=time.perf_counter()-t1)
                gpu_watch.write(out,receipt)
                print(task,start,len(cur),batch.input_ids.size(1),sum(map(len,gen)),round(receipt['seconds'],3),
                      'elapsed',round(time.perf_counter()-t0,2),flush=True)
    if args.device=='cuda:0':
        guard.close()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--data',type=Path,default=DEFAULT)
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--task',choices=TASKS,nargs='+',default=TASKS)
    p.add_argument('--offline',action='store_true')
    main(p.parse_args())

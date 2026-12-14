"""Score generated short answers or replay the complete public vote records offline."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from . import data, fresh_qa_generate as g, fresh_smol as s, price_transfer as pt

OUT=g.ROOT/'results/maj'
SQUAD='fff72374f535aadddb8e75eade4e820b6fe9ff90f16d4f29e88e442f8d2e9eb8'
KEYS=('combined','veto4','veto5')
RULES=(*KEYS,*(k+'_raw' for k in KEYS),'asc90','asc95','f2r')
DESIGNS={k:dict(kind='pooled' if k in KEYS else 'raw',
                weights={k.removesuffix('_raw'):1.},full=0.) for k in RULES}

def encode(args,followup=False):
    from transformers.data.metrics import squad_metrics as sm
    from transformers import AutoTokenizer
    assert data.digest(Path(sm.__file__))==SQUAD
    root=args.data/('extra' if followup else '')/('smol' if args.smol else 'runs')
    width=4 if followup else 3
    if followup:
        from . import forecast as f, followup_generate as fg
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,padding_side='left')
    receipt=json.loads((root/'nq'/('0'*width+'.json')).read_text())['key']['info']
    assert receipt['model']==(s.REV if args.smol else '7ae557604adf67be50417f59c2c2f167def9a775')
    if args.smol:
        assert receipt['wrapper']==data.digest(Path(s.__file__)) and receipt['extension']==data.digest(s.PLAN)
    assert receipt['plan']==data.digest(g.PLAN) and receipt['code']==data.digest(Path(g.__file__))
    assert [receipt[k] for k in ('seed','K','cap','top_k','temp')]==[g.SEED,g.K,g.CAP,20,.8]
    if followup:
        assert receipt['forecast']==data.digest(f.OUT)
        assert receipt['followup_plan']==data.digest(f.PLAN)
        assert receipt['followup_code']==data.digest(Path(fg.__file__))
    eos=set(np.atleast_1d(receipt['eos']).tolist())
    assert tok.eos_token_id in eos
    batch=receipt['batch']
    votes=dict(model='HuggingFaceTB/SmolLM2-1.7B-Instruct' if args.smol else 'Qwen/Qwen2.5-0.5B-Instruct',
               collection=receipt,manifest=data.digest(g.SOURCES),normalizer=SQUAD,tasks={})
    for task in (f.TASKS if followup else g.TASKS):
        rows=(fg.questions if followup else g.prompts)(task,args.data,offline=True)
        order=sorted(rows,key=lambda x:len(tok.encode(x[1])))
        by_id={}
        for start in range(0,len(rows),batch):
            cur=order[start:start+batch]
            rec=json.loads((root/task/f'{start:0{width}d}.json').read_text())
            assert rec['key']==dict(info=receipt,indices=[i for i,_,_ in cur],
                                     prompt_hash=[g.hashstr(x) for _,x,_ in cur])
            tokens=rec['tokens']
            assert len(tokens)==len(cur)*g.K
            texts=tok.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for j,(idx,_,gold) in enumerate(cur):
                assert idx not in by_id
                seen={}
                group=by_id[idx]=[]
                for t in range(j*g.K,(j+1)*g.K):
                    ids=tokens[t]
                    ended=ids[-1] in eos
                    assert 1<=len(ids)<=g.CAP and (ended or len(ids)==g.CAP) and not eos.intersection(ids[:-1])
                    text=texts[t].strip()
                    if task=='obqa':
                        m=re.fullmatch(r'([A-D])[.)]?',text)
                        key=m.group(1) if m else ''
                        y=key in gold
                    else:
                        key=sm.normalize_answer(text)
                        y=any(sm.compute_exact(ref,text) for ref in gold)
                    cls=seen.setdefault(key,len(seen)) if key else -1
                    group.append([cls,int(bool(key and y)),len(ids),int(ended)])
        votes['tasks'][task]=[[i,by_id[i]] for i,_,_ in rows]
    return votes

def evaluate(votes,size=g.N,modes=('strict','flexible')):
    out=dict(model=votes['model'],tasks={})
    for task in votes['tasks']:
        ids,panels=zip(*votes['tasks'][task],strict=True)
        assert len(ids)==len(set(ids))==size
        cls,y,tokens,ended=np.asarray(panels).transpose(2,0,1)
        assert cls.shape==(size,g.K) and not np.any(y[cls<0])
        assert np.isin(ended,[0,1]).all() and np.all(tokens[ended==0]==g.CAP)
        cell=out['tasks'][task]=dict(slots=int(cls.size),no_eos=int((ended==0).sum()))
        for mode in modes:
            ok=(cls>=0) & ((ended==1)|(mode=='flexible'))
            groups=np.where(ok,cls,-1)
            hits=ok&(y==1)
            d=pt.extract(groups,hits,tokens)
            stats=pt.evaluate(d,DESIGNS,size=size)
            stats.update(invalid=int((~ok).sum()),empty_panels=int((~ok.any(axis=1)).sum()),
                         positive=int(hits.sum()),decomposition={})
            for k in KEYS:
                raw,adj=(stats['methods'][p] for p in (k+'_raw',k))
                assert raw['saving_pct']==adj['saving_pct']
                removed=raw['bias_pp']**2
                gain=raw['rmse_pp']**2-adj['rmse_pp']**2
                assert removed-gain>=-1e-12
                stats['decomposition'][k]=dict(bias_sq_removed_pp2=removed,
                              variance_added_pp2=removed-gain,mse_gain_pp2=gain)
            cell[mode]=stats
            print(votes['model'],task,mode,'target',round(stats['target_pct'],3),'failures',stats['invalid'],
                  'of',cls.size,flush=True)
            print(' '.join(f"{k} {r['saving_pct']:.2f}/{r['rmse_pp']:.3f}" for k,r in stats['methods'].items()),flush=True)
    return out

def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():
            check(v,b[k])
    elif isinstance(a,float):
        assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-10),(a,b)
    else:
        assert a==b,(a,b)

def run(args):
    stem='fresh_qa_smol' if args.smol else 'fresh_qa'
    path=args.out/(stem+'_votes.json')
    result=args.out/(stem+'.json')
    if args.replay:
        v=json.loads(path.read_text())
    else:
        v=encode(args)
        args.out.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(v,separators=(',',':'))+'\n')
    obj=evaluate(v)
    obj.update(votes_sha256=data.digest(path),unit='Conditional RMSE in pp, generation tokens saved in percent.')
    if args.replay:
        check(obj,json.loads(result.read_text()))
        print('Verified against released summaries.')
    else:
        result.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smol',action='store_true')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--data',type=Path,default=g.DEFAULT)
    p.add_argument('--model-dir',type=Path,default=g.MODEL)
    p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args())

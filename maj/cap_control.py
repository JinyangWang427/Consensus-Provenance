"""Counterfactual prefix cuts on existing GSM texts, retaining each 32-slot panel."""
import argparse
from collections import Counter,defaultdict
import json
from math import sqrt
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import gsm_data as gsm, gsm_new, score, screen
from .evaluate import ROOT
from .open_baseline import Engine,full_score

CAPS=(128,512,None)
METHODS=('asc95','f2r','zeros','combined')


def convert(data):
    raw=data/'raw/gsm'
    assert gsm.digest(raw/'tokenizer.json')==gsm.TOKENIZER[1]
    tok=Tokenizer.from_file(str(raw/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    with np.load(data/'gsm_new.npz',allow_pickle=False) as f:
        bank={k:f[k] for k in f.files}
    tables=defaultdict(list)
    counts=defaultdict(Counter)
    i=0
    for j,(size,sha) in enumerate(gsm_new.SHARDS,3):
        path=raw/f'test-{j:05}-of-00005.parquet'
        assert path.stat().st_size==size and gsm.digest(path)==sha
        for uid,gold,texts in gsm.rows(path):
            assert bank['ids'][i]==uid
            texts=texts[:32]
            enc=tok.encode_batch_fast(texts,add_special_tokens=False)
            lengths=[len(v.ids) for v in enc]
            assert lengths==bank['tokens'][i,:32].tolist()
            original=[gsm.parse(text) for text in texts]
            for cap in CAPS:
                key=str(cap or 'released')
                parsed=[]
                fees=[]
                for text,item,l,ref in zip(texts,enc,lengths,original,strict=True):
                    cut=cap is not None and l>cap
                    if cut:
                        text=tok.decode(item.ids[:cap],skip_special_tokens=False)
                    value,channel=gsm.parse(text) if cut else ref
                    fees.append(cap if cut else l)
                    parsed.append((value,channel))
                    counts[key].update(dict(slots=1,cut=int(cut),fallback=int(channel=='fallback'),
                            fallback_on_cut=int(cut and channel=='fallback'),
                            changed_answer=int(value!=ref[0]),
                            changed_grade=int((value==gold)!=(ref[0]==gold)),
                            explicit=int(channel in ('marker','box'))))
                for mode in ('flexible','explicit'):
                    classes={}
                    rows=[]
                    for (value,channel),fee in zip(parsed,fees):
                        if mode=='explicit' and channel not in ('box','marker'):
                            value=None
                        label=-1 if value is None else classes.setdefault(value,len(classes))
                        rows.append((label,int(value==gold),fee))
                    if cap is None and mode=='flexible':
                        assert list(zip(bank['group'][i,:32].tolist(),bank['grade'][i,:32].tolist(),lengths))==rows
                    tables[key,mode].append(rows)
            i+=1
        print('Validated',i,'rows',flush=True)
    assert i==483
    return tables,counts


def compare(engine,panels,base):
    targets=[full_score(r) for r in panels]
    n=len(panels)
    cost=sum(t for row in panels for _,_,t in row)
    results={}
    for method in METHODS:
        bills=mean=variance=total=0.
        for rows,y in zip(panels,targets):
            obs=engine.run(method,iter(rows).__next__)
            total+=obs.score
            if method in ('combined','zeros'):
                p=screen.design(*zip(*rows),16,method)
                b=0.
                q=1-p.early
                v=float(p.risk+(p.bias**2/q if q else 0))
            else:
                p=score.panel(*zip(*rows),method)
                b=float(p.bias)
                v=float(p.risk-p.bias**2)
            assert float(p.target)==y
            mean+=b
            variance+=v
            bills+=float(p.tokens)
        results[method]=dict(released_order_score_pct=100*total/n,
                             expected_saved_pct=100*(1-bills/cost),
                             conditional_rmse_pp=100*sqrt(variance+mean**2)/n)
    return dict(full_score_pct=100*sum(targets)/n,full_tokens=cost,
                all_invalid=sum(all(v==-1 for v,_,_ in row) for row in panels),
                changed_full_grades=sum(y!=r for y,r in zip(targets,base)),
                mean_absolute_full_grade_shift_pp=100*sum(abs(y-r) for y,r in zip(targets,base))/n,
                methods=results)


def main(args):
    engine=Engine(args.data,args.cache,args.offline)
    tables,counts=convert(args.data)
    records={}
    for mode in ('flexible','explicit'):
        full=list(map(full_score,tables['released',mode]))
        for cap in CAPS:
            key=str(cap or 'released')
            cell=records.setdefault(key,dict(counts=counts[key]))
            row=cell[mode]=compare(engine,tables[key,mode],full)
            print(mode,key,round(row['full_score_pct'],4),row['changed_full_grades'],cell['counts'])
    return dict(scope='Post hoc. First 32 slots on the same 483 published GSM questions. '
                'Re-tokenized Qwen 0.5B Base text, no access to original EOS. A cut is '
                'known if the text was longer. Each RMSE is relative to the corresponding '
                'cut-specific full score. The same uncut parser supplies the shift reference. '
                'Savings use the corresponding cut-specific full token denominator.',
                n=483,slot_count=32,tokenizer_digest=gsm.TOKENIZER[1],cuts=records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/cap_control.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(main(args),indent=2,allow_nan=False)+'\n')

"""Freeze on one split, evaluate new slots on a different split. Run as a module."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

from . import gsm_data as g, gsm_new, gsm_repeat, price_transfer as pt, screen, mixture
from .evaluate import ROOT

SIZES=(726,483)
LENGTHS=(8,12,20,24,28)
MODES=('flexible','explicit')
OUT=ROOT/'results/maj'


def arrays(data,test):
    ids,previous=gsm_repeat.inventory(data)
    if test:
        ids=ids[726:]
        paths=[data/'raw/gsm'/f'test-{i:05}-of-00005.parquet' for i in (3,4)]
        for p,(_,digest) in zip(paths,gsm_new.SHARDS,strict=True):
            assert g.digest(p)==digest
        tok=data/'raw/gsm/tokenizer.json'
        assert g.digest(tok)==g.TOKENIZER[1]
        start,width=128,64
    else:
        ids=ids[:726]
        tok,paths,_=g.inputs(data,offline=True)
        start,width=64,32
    tokenizer=g.tokenizers.Tokenizer.from_file(str(tok))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    assert g.tokenizers.__version__==previous['gsm']['tokenizers_version']
    labels=[]; grades=[]; lengths=[]; explicit=[]
    old_checks=0
    if not test:
        with np.load(data/'gsm_repeat.npz',allow_pickle=False) as old:
            expected={k:old[k][:726,:32] for k in ('group','grade','tokens','explicit')}
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2,columns=['prompt','ground_truth','completions'],use_threads=False):
            for i in range(len(batch)):
                ix=len(labels)
                assert sha256(g.normalized(batch.column(0)[i].as_py()).encode()).hexdigest()==ids[ix]
                gold=batch.column(1)[i].as_py()
                slots=batch.column(2)[i].values
                assert len(slots)==1024 and type(gold) is int
                texts=slots.slice(start,width).to_pylist()
                tokens=[len(enc.ids) for enc in tokenizer.encode_batch_fast(texts,add_special_tokens=False)]
                def encode(parser):
                    values,tags=zip(*(parser(t) for t in texts))
                    group={}
                    return ([-1 if v is None else group.setdefault(v,len(group)) for v in values],
                            [v==gold for v in values],
                            [tag in ('box','marker') for tag in tags])
                if not test:
                    a,b,c=encode(g.parse)
                    for key,v in zip(('group','grade','explicit','tokens'),(a,b,c,tokens),strict=True):
                        np.testing.assert_array_equal(expected[key][ix],v)
                    old_checks+=width
                a,b,c=encode(g.parse_currency_fixed)
                labels.append(a)
                grades.append(b)
                explicit.append(c)
                lengths.append(tokens)
    assert len(labels)==len(ids)
    if not test:
        assert old_checks==726*32
    x,y,t,m=map(np.array,(labels,grades,lengths,explicit))
    return dict(flexible=(x,y,t),explicit=(np.where(m,x,-1),y&m,t))


def features(arrays):
    d=pt.extract(*arrays)
    extra=np.empty((len(d),len(LENGTHS),4))
    for i,row in enumerate(zip(*arrays)):
        for j,L in enumerate(LENGTHS):
            z=screen.design(*row,L,'combined')
            assert float(z.target)==d.y[i]
            extra[i,j]=z.early,z.bias,z.risk,z.tokens
    return mixture.Data(*(np.column_stack((a,extra[:,:,k])) for k,a in enumerate((d.e,d.b,d.R,d.c))),
                        d.t,d.y,d.names+tuple('combined'+str(L) for L in LENGTHS))


def freeze(data):
    cal=arrays(data,False)
    result={}
    for name,rows in cal.items():
        d=features(rows)
        designs,gaps=pt.calibrate(d,size=SIZES[1],cal_size=SIZES[0])
        result[name]=dict(calibration_tokens=int(d.t.sum()),solver_gap_pp=gaps,designs=designs)
        print(name,{k:round(v,5) for k,v in designs['pooled']['weights'].items() if v>1.e-8})
    return dict(calibration='First 726 prompts, positions 65-96. Currency fix. 0.45 pp for n=483.',
                extra_horizons=LENGTHS,models=result)


def evaluate(data,lock):
    spec=json.loads(lock.read_text())
    assert tuple(spec['extra_horizons'])==LENGTHS and tuple(spec['models'])==MODES
    result=dict(lock_sha256=g.digest(lock),scope='Same 483 known prompts. Positions 129-160 and 161-192. '
                'Separate targets. Currency corrected. Fixed random-order replay, re-encoded tokens.',panels={})
    tests=arrays(data,True)
    for name,rows in tests.items():
        policy=spec['models'][name]
        for off in (0,32):
            d=features([a[:,off:off+32] for a in rows])
            obs=pt.evaluate(d,policy['designs'],size=SIZES[1])
            for k in ('zero_lp','tuned_raw','asc_f2r_pool','active','pooled'):
                m=obs['methods'][k]
                m['net_saving_pct']=m['saving_pct']-100*policy['calibration_tokens']/obs['full_tokens']
            result['panels'][f'{name}@{off+128}']=obs
            print(name,off+128,obs['methods']['combined'],obs['methods']['pooled'],flush=True)
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=g.DEFAULT)
    p.add_argument('--lock',type=Path,default=OUT/'gsm_policy.json')
    p.add_argument('--out',type=Path,default=OUT/'gsm_transfer.json')
    p.add_argument('--freeze',action='store_true')
    a=p.parse_args()
    if a.freeze and a.lock.exists():
        raise FileExistsError('Use a new --lock path for each refit')
    z=freeze(a.data) if a.freeze else evaluate(a.data,a.lock)
    (a.lock if a.freeze else a.out).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')

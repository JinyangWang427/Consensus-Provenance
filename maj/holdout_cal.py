"""Post hoc SuperGPQA transfer with exactly 100 separate calibration questions.
See holdout_cal_protocol.md. NPZ intermediates are private local cache files.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import holdout as h, price_transfer as pt

BASE=h.ROOT/'results/maj/holdout_lite.json'
PLAN=h.ROOT/'maj/holdout_cal_protocol.md'
FITTED=('pooled','active','tuned_raw')


def arrays(paths,ref):
    """Read only six metadata fields, sorted by UUID hash rather than stage ID."""
    bank={}
    for path in paths:
        tab=pq.read_table(path,columns=['uuid','seed','evalscope_extracted_answer',
             'evalscope_is_correct','num_completion_tokens','ground_truth'],use_threads=False)
        assert len(tab)==8000
        a=tab['evalscope_extracted_answer'].to_pylist()
        g=tab['evalscope_is_correct'].to_pylist()
        t=tab['num_completion_tokens'].to_pylist()
        for j in range(0,len(tab),80):
            sub=tab.slice(j,80)
            key,=sub['uuid'].unique().to_pylist()
            correct,=sub['ground_truth'].unique().to_pylist()
            assert key not in bank and sub['seed'].to_pylist()==list(range(80))
            names={}
            rows=[]
            for i in range(j,j+64):
                label=h.atom(a[i])
                assert int((label or '').upper()==correct)==g[i]
                rows.append((-1 if label is None else names.setdefault(label,len(names)),g[i],t[i]))
            bank[key]=rows
    ids=sorted(bank,key=lambda s:sha256(s.encode()).hexdigest())
    assert len(ids)==3600 and ids[3500:]==ref['unused_uuids']
    assert sha256('\n'.join(ids).encode()).hexdigest()==ref['order_sha256']
    return np.asarray([bank[i] for i in ids],dtype=np.int64),np.asarray(ids)


def source(args,ref):
    args.source='lite'
    for (model,task),paths in h.source_files(args):
        assert task=='super_gpqa'
        values,ids=arrays(paths,ref)
        yield model,values,ids


def aggregate(cells):
    summary={}
    for key in cells[0]['methods']:
        rows=[r['methods'][key] for r in cells]
        bills=np.array([x['full_tokens'] for x in cells],dtype=float)
        fees=np.array([x['cal_tokens'] if key in FITTED else 0 for x in cells])
        saved=np.array([r['saving_pct'] for r in rows])
        err=np.array([r['rmse_pp'] for r in rows])
        by_block={}
        for i,r in enumerate(cells):
            by_block.setdefault((r['model'],r['start']),[]).append(i)
        def net(ix):
            assert len(ix)==7 and len(set(fees[ix]))==1
            return float((saved[ix]@bills[ix]-100*fees[ix[0]])/bills[ix].sum())
        summary[key]=dict(saving_pct=float(saved.mean()),rmse_pp=float(np.sqrt((err**2).mean())),
            mean_absolute_bias_pp=float(np.mean([abs(r['bias_pp']) for r in rows])),
            passed=int(((saved>=25)&(err<=.5)).sum()),conditions=len(rows),
            net_once_500_pct=float(np.mean(saved-100*fees/bills)),
            net_once_3500_pct=float(np.mean([net(ix) for ix in by_block.values()])))
    return summary


def extract(arr):
    return pt.extract(*(arr[:,:,j] for j in range(3)))


def evaluate(args):
    model,values,ids,reference=args
    cal=extract(values[3500:,:32])
    policies,gaps=pt.calibrate(cal,size=500,cal_size=100)
    designs={key:policies[key] for key in (*FITTED,'combined','asc90','asc95','f2r')}
    for name in ('veto4','veto5'):
        for kind,suffix in [('pooled',''),('raw','_raw')]:
            designs[name+suffix]=dict(weights={name:1.},kind=kind,full=0.)
    print(model,'fit',[(k,{a:round(b,6) for a,b in designs[k]['weights'].items() if b>1.e-7})
                             for k in FITTED],flush=True)
    fees=int(cal.t.sum())
    cells=[]
    zero={'veto4':0,'veto5':0}
    for start in [0,32]:
        for j in range(7):
            ref=reference[start,j]
            d=extract(values[j*500:(j+1)*500,start:start+32])
            for name in zero:
                k=d.names.index(name)
                absent=d.e[:,k]==1.
                assert (d.b[absent,k]==0.).all()
                zero[name]+=int(absent.sum())
            rec=pt.evaluate(d,designs)
            assert rec['full_tokens']==ref['full_tokens']
            assert abs(rec['target_pct']-ref['target_pct'])<1.e-10
            for k in ('combined','asc90','asc95','f2r'):
                for field in ('bias_pp','rmse_pp','saving_pct'):
                    assert abs(rec['methods'][k][field]-ref['methods'][k][field])<1.e-9
            for name in zero:
                a,b=rec['methods'][name],rec['methods'][name+'_raw']
                assert a['saving_pct']==b['saving_pct'] and a['bias_pp']==0.
            rec.update(model=model,start=start,group=j,cal_tokens=fees)
            cells.append(rec)
    summary=aggregate(cells)
    print(model,'done',summary['pooled'],flush=True)
    return model,dict(calibration_tokens=fees,calibration_sha256=sha256(values[3500:,:32].astype('<i8').tobytes()).hexdigest(),
         policies=designs,gaps_pp=gaps,zero_completion_count=zero,conditions=cells,summary=summary)


def main(args):
    from concurrent.futures import ProcessPoolExecutor
    assert __debug__
    ref=json.loads(BASE.read_bytes())
    out=dict(plan_sha256=h.data.digest(PLAN),holdout_lite_sha256=h.data.digest(BASE),models={})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs=[]
        for model,values,ids in source(args,ref):
            reference={(x['start'],x['group']):x for x in ref['conditions']['published'] if x['model']==model}
            jobs.append(pool.submit(evaluate,(model,values,ids,reference)))
        for job in jobs:
            model,r=job.result()
            out['models'][model]=r
    flat=[x for o in out['models'].values() for x in o['conditions']]
    assert len(flat)==56
    out['summary']=aggregate(flat)
    print(out['summary'],flush=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=h.data.DEFAULT)
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--out',type=Path,default=h.ROOT/'results/maj/holdout_cal.json')
    main(p.parse_args())

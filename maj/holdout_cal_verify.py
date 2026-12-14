"""Check held-out transfer accounting and recompute veto4/5 moments with rational arithmetic.

The optional --replay flag reads the cached/pinned SuperGPQA sources.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from collections import Counter
from math import fsum, isclose, sqrt
import json
from statistics import mean

from . import holdout_cal as cal
from . import holdout as h

OUT=h.ROOT/'results/maj/holdout_cal.json'


def archive():
    out=json.loads(OUT.read_bytes())
    assert out['plan_sha256']==h.data.digest(cal.PLAN)
    assert out['holdout_lite_sha256']==h.data.digest(cal.BASE)
    ref=json.loads(cal.BASE.read_bytes())
    saved={(v['model'],v['start'],v['group']):v for v in ref['conditions']['published']}
    flat=[]
    for model,rec in out['models'].items():
        assert rec['calibration_tokens']>0
        for key in cal.FITTED:
            policy=rec['policies'][key]
            assert policy['calibration']['rmse_pp']<=.45001
            assert isclose(sum(policy['weights'].values())+policy['full'],1.)
        for x in rec['conditions']:
            target=saved.pop((model,x['start'],x['group']))
            assert x['cal_tokens']==rec['calibration_tokens']
            assert target['full_tokens']==x['full_tokens']
            assert abs(target['target_pct']-x['target_pct'])<1.e-10
            flat.append(x)
    assert not saved and len(flat)==56
    for name,summary in out['summary'].items():
        values=[x['methods'][name] for x in flat]
        gross=mean(x['saving_pct'] for x in values)
        net=gross-mean(100*x['cal_tokens']/x['full_tokens'] if name in cal.FITTED else 0 for x in flat)
        assert isclose(gross,summary['saving_pct'])
        assert isclose(net,summary['net_once_500_pct'])
        net_blocks=[]
        for rec in out['models'].values():
            for start in (0,32):
                rows=[x for x in rec['conditions'] if x['start']==start]
                bills=sum(x['full_tokens'] for x in rows)
                paid=sum(x['full_tokens']*(1-x['methods'][name]['saving_pct']/100) for x in rows)
                paid+=rec['calibration_tokens'] if name in cal.FITTED else 0
                net_blocks.append(100*(1-paid/bills))
        assert isclose(mean(net_blocks),summary['net_once_3500_pct'])
        assert isclose(sqrt(mean(x['rmse_pp']**2 for x in values)),summary['rmse_pp'])
        assert sum(x['rmse_pp']<=.5 and x['saving_pct']>=25 for x in values)==summary['passed']
    print('verified 56 conditions and 500/3500 net savings')
    return out,ref


def replay(args,out,ref):
    for model,values,_ in cal.source(args,ref):
        rec=out['models'][model]
        assert int(values[3500:,:32,2].sum())==rec['calibration_tokens']
        assert sha256(values[3500:,:32].astype('<i8').tobytes()).hexdigest()==rec['calibration_sha256']
        zero_counts=Counter()
        for group in rec['conditions']:
            i=group['group']*500
            s=group['start']
            panels=values[i:i+500,s:s+32]
            assert int(panels[:,:,2].sum())==group['full_tokens']
            for name in ['veto4','veto5']:
                # Integrate the three possible terminal values directly. At completion
                # the raw score has zero error and the corrected value is constant.
                b,raw_v,cor_v,fees=[],[],[],[]
                for panel in panels:
                    p=h.score.panel(*panel.T,name)
                    one=p.bias+p.early*p.target
                    zero=p.early-one
                    q=1-p.early
                    assert min(one,zero,q)>=0
                    if q==0:
                        assert one==p.target
                        zero_counts[name]+=1
                    error=one*(1-p.target)-zero*p.target
                    r=one*(1-p.target)**2+zero*p.target**2
                    u=q*(p.complete(0)-p.target)**2
                    assert error+q*(p.complete(0)-p.target)==0
                    b.append(float(error))
                    raw_v.append(float(r-error**2))
                    cor_v.append(float(r+u))
                    fees.append(float(p.tokens))
                for suffix,v,bias in [('_raw',raw_v,fsum(b)),('',cor_v,0.)]:
                    m=group['methods'][name+suffix]
                    assert abs(m['saving_pct']-100*(1-fsum(fees)/group['full_tokens']))<1.e-10
                    assert abs(m['rmse_pp']-100*sqrt(fsum(v)+bias*bias)/500)<1.e-10
                    assert abs(m['bias_pp']-100*bias/500)<1.e-10
        assert dict(zero_counts)==rec['zero_completion_count']
        print(model,'verified 14 conditions with rational terminal values',flush=True)


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=h.data.DEFAULT)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    args.cache=None
    out,ref=archive()
    if args.replay:
        replay(args,out,ref)

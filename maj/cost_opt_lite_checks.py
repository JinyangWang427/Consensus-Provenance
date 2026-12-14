"""Verify saved SuperGPQA metrics and compare matched UUID groups."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SEED=258412


def load(name):
    return (ROOT/'results/maj'/f'{name}.json').read_bytes()


def run():
    src=load('cost_opt_lite')
    fit=load('holdout_cal')
    x,y=json.loads(src),json.loads(fit)
    assert x['protocol_sha256']==sha256((ROOT/'maj/cost_opt_lite_protocol.md').read_bytes()).hexdigest()
    assert x['reference_sha256']==sha256(load('holdout_lite')).hexdigest()==y['holdout_lite_sha256']
    assert len(x['models'])==4 and x['models'].keys()==y['models'].keys()
    assert x['fit']+x['val']==100
    names=list(x['summary'])
    matrices={key:[] for key in names+['veto4','pooled']}
    out=dict(cost_opt_lite_sha256=sha256(src).hexdigest(),holdout_cal_sha256=sha256(fit).hexdigest(),
             net={},paired={},seed=SEED,note='Each paired difference is reference minus control, conditional on fitted policies and observed panels. Bootstrap resamples seven UUID groups jointly within configurations and seed blocks.')
    for model,rec in x['models'].items():
        ref=y['models'][model]
        assert rec['calibration_tokens']==ref['calibration_tokens']
        assert len(rec['cells'])==len(ref['conditions'])==14
        for i,(a,b) in enumerate(zip(rec['cells'],ref['conditions'],strict=True)):
            assert all(a[k]==b[k] for k in ('model','start','group','full_tokens'))
            assert (a['group'],a['start'])==(i%7,32*(i//7))
            assert all(a['methods'][k]['asi_abs_diff']<1.e-11 for k in names if k.startswith('adaptive'))
            for key in matrices:
                v=(a if key in names else b)['methods'][key]
                matrices[key].append([v['saving_pct'],v['rmse_pp']**2,b['full_tokens'],b['cal_tokens']])
        for key in names:
            r=np.array(matrices[key][-14:-7])
            net=(r[:,0]@r[:,2]-100*r[0,3])/r[:,2].sum()
            assert abs(net-rec['summary'][key]['net_first3500_saving_pct'])<1.e-10
    def collapse(r):
        return np.stack((r[...,0],np.sqrt(r[...,1])),axis=-1)
    for key in matrices:
        r=np.asarray(matrices[key])
        target=(x if key in names else y)['summary'][key]
        assert abs(r[:,0].mean()-target['saving_pct'])<1.e-10
        assert abs(np.sqrt(r[:,1].mean())-target['rmse_pp'])<1.e-10
        assert int(((r[:,0]>=25)&(r[:,1]<=.5**2)).sum())==target['passed']
        if key in names:
            totals=r.reshape(8,7,4)
            actual=(totals[:,:,0]*totals[:,:,2]).sum(axis=1)
            paid=100*totals[:,0,3]
            costs=totals[:,:,2].sum(axis=1)
            out['net'][key]=dict(net_once_3500_pct=np.mean((actual-paid)/costs),
                                  net_once_500_pct=np.mean(r[:,0]-100*r[:,3]/r[:,2]))
        matrices[key]=r[:,:2].reshape(8,7,2).mean(0)
    ix=np.random.default_rng(SEED).integers(0,7,size=(10000,7))
    for left in ('pooled','veto4'):
        a=matrices[left]
        out['paired'][left]={}
        for right in names:
            b=matrices[right]
            delta=collapse(a.mean(0))-collapse(b.mean(0))
            diffs=collapse(a[ix].mean(1))-collapse(b[ix].mean(1))
            bounds=np.percentile(diffs,[2.5,97.5],axis=0)
            out['paired'][left][right]={k:dict(delta_pp=delta[i],percentile95_pp=bounds[:,i].tolist())
                                       for i,k in enumerate(('saving','rmse'))}
    print(out)
    (ROOT/'results/maj/cost_opt_lite_checks.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()

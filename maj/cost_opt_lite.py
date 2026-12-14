"""Exploratory SuperGPQA calibration of two active auditing controls.

Uses the same fixed 56 test conditions as holdout.py. The final 100 of 3600
UUIDs serve only for fitting and calibration. See cost_opt_lite_protocol.md.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from . import cost_opt as co, holdout_cal, ppat
from .cost_opt import K, SIZE, ROOT

SEED, TEST, FIT, VAL = 749723, 3500, 70, 30
PLAN = ROOT/'maj/cost_opt_lite_protocol.md'


def data_for(a):
    g,y,t = (a[:,:,j] for j in range(3))
    assert -1<=g.min() and g.max()<64 and not y[g<0].any()
    assert set(np.unique(y))<={0,1} and t.min()>0
    return g,y.astype(bool),t


def tune_ppat(va,model,rng):
    """Balanced plug-in approximation to the 500-item acquisition process."""
    ids=rng.permutation(VAL)
    assert VAL==30 and SIZE==500
    keys={k:('shifted',) for k in model}
    stats={k:np.zeros((2,SIZE)) for k in model}
    multiplicity=np.zeros(VAL)
    for j in range(3):
        # Each ID receives its seventeenth copy in exactly two pseudo-pools.
        counts=np.full(VAL,17)
        counts[ids[10*j:10*(j+1)]]=16
        multiplicity+=counts
        sample=np.repeat(np.arange(VAL),counts)
        assert len(sample)==SIZE
        g,y,t=data_for(va[sample])
        for k,method,_,_,v,bill,*_ in ppat.experiments(
                g,y,t,ppat.phase.truth(g,y),model,keys,rng):
            assert method=='shifted'
            stats[k]+=np.array([bill.mean(axis=0)/t.sum(),v.mean(axis=0)])/(3*ppat.BATCHES)
    assert (multiplicity==50).all()
    traces=[]
    chosen={}
    for k,(cost,var) in stats.items():
        for goal in co.GOALS:
            if goal=='budget40':
                if cost[0]>.4:
                    continue
                pos=int(np.argmin(np.where(cost<=.4,var,np.inf)))
                rank=var[pos]
            else:
                pos=int(np.flatnonzero(var<=.0045**2)[0])
                rank=cost[pos]
            row=dict(method='shifted',k=k,goal=goal,m=pos+1,
                     lead=k//100,cap=k%100,val_cost=cost[pos],
                     val_rmse_pp=100*np.sqrt(var[pos]))
            traces.append(row)
            name='ppat_'+goal
            if name not in chosen or rank<chosen[name][0]:
                chosen[name]=(rank,row)
    assert len(chosen)==2
    return {k:v[1] for k,v in chosen.items()},traces


def aggregate(cells,ppat_rows,cal=None):
    out=co.aggregate(cells)
    out.update(ppat.summary(ppat_rows))
    for name,row in out.items():
        if name.startswith('ppat'):
            for c in cells:
                assert name in c['ppat']
            row['passed']=sum(c['ppat'][name]['saving_pct']>=25
                              and c['ppat'][name]['rmse_pp']<=.5 for c in cells)
        if cal is not None:
            assert len(cells)==14
            first=[c for c in cells if c['start']==0]
            table='ppat' if name.startswith('ppat') else 'methods'
            saved=sum(c['full_tokens']*c[table][name]['saving_pct'] for c in first)
            row['net_first3500_saving_pct']=(saved-100*cal)/sum(c['full_tokens'] for c in first)
    return out


def run(args):
    _,estimator=co.check_wheel(args.wheel)
    upstream,meta=ppat.load(args)
    raw=holdout_cal.BASE.read_bytes()
    ref=json.loads(raw)
    original={(c['model'],c['start'],c['group']):c for c in ref['conditions']['published']}
    assert len(original)==56 and len(ref['unused_uuids'])==FIT+VAL
    out=dict(protocol_sha256=sha256(PLAN.read_bytes()).hexdigest(),
             reference_sha256=sha256(raw).hexdigest(),ppat=meta,glide_sha256=co.GLIDE_SHA,
             models={},seed=SEED,fit=FIT,val=VAL,audit_orders=co.R,
             ppat_orders=ppat.BATCHES*ppat.phase.R,ppat_draw_checks=0,
             scope='Post hoc. PPAT uses three balanced pseudo-pools sampled from 30 validation questions. Test pools have 500 distinct UUIDs each. Gross expected generation-token savings exclude calibration.')
    all_cells=[]
    all_ppat=[]
    for m,(model,a,ids) in enumerate(holdout_cal.source(args,ref)):
        assert list(ids[TEST:])==ref['unused_uuids']
        assert not set(ids[TEST:]).intersection(ids[:TEST])
        assert a.shape==(TEST+FIT+VAL,2*K,3)
        cal=a[TEST:,:K]
        cal_bill=int(cal[:,:,2].sum())
        trial=co.replay(*data_for(cal),[SEED,m,0])
        tr,va=trial.subset(0,FIT),trial.subset(FIT,FIT+VAL)
        fit=co.learn(tr)
        plans=co.schedules(tr,fit)
        policy,grid=co.tune_dp(va,fit,plans)
        # For Bernoulli audits dividing average item variance by 500 forecasts
        # the benchmark mean variance. No duplicated validation prompts needed.
        rng=lambda *vals:np.random.default_rng([SEED,m,*vals])
        proxy=ppat.lookup(*data_for(cal[:FIT]),rng(1),True)
        chosen,trace=tune_ppat(cal[FIT:],proxy,rng(2))
        print(model,policy,chosen,flush=True)
        obj=out['models'][model]=dict(calibration_tokens=cal_bill,
            selected=dict(adaptive=policy,ppat=chosen),trials=dict(adaptive=grid,ppat=trace),
            cells=[])
        cells=obj['cells']
        runs=[]
        for start in (0,K):
            for j in range(7):
                source=original[model,start,j]
                test=a[j*SIZE:(j+1)*SIZE,start:start+K]
                g,y,t=data_for(test)
                x=co.replay(g,y,t,[SEED,m,3,start,j])
                assert abs(100*x.ans.mean()-source['target_pct'])<1.e-9
                assert int(t.sum())==source['full_tokens']
                metrics=co.evaluate(x,fit,None,estimator,plans,
                                    dict(glide={},adaptive=policy),[SEED,m,4,start,j])
                results,count=ppat.evaluate(upstream,g,y,t,proxy,chosen,source,rng(5,start,j))
                out['ppat_draw_checks']+=count
                runs.append(results)
                cells.append(dict(model=model,start=start,group=j,full_tokens=source['full_tokens'],
                                  methods=metrics,ppat=ppat.summary([results])))
        obj['summary']=aggregate(cells,runs,cal_bill)
        print(model,obj['summary'],flush=True)
        all_cells.extend(cells)
        all_ppat.extend(runs)
    assert len(all_cells)==56
    out['summary']=aggregate(all_cells,all_ppat)
    for cell in all_cells:
        for row in cell['methods'].values():
            del row['repvar'],row['repcost']
        cell['methods'].update(cell.pop('ppat'))
    print(out['summary'],flush=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/maj')
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--wheel',type=Path,default=ROOT/'data/maj/cost_opt'/co.WHEEL)
    p.add_argument('--out',type=Path,default=ROOT/'results/maj/cost_opt_lite.json')
    run(p.parse_args())

"""Post hoc diagnostic for two-person opposition and assumption sensitivity.

Use exactly the items from the stored full and selective evaluations. The
pooled single-vote rate uses outcomes and is only a diagnostic of aggregation.
All other forecasts use source counts alone.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from curve_replay import ROOT, aggregate, prompt_joint, rows, read, close, project
from theory.exchangeable import Q, decoder as finite, maximin_policy, radius as risk
from theory.curve_decoder import decoder as iid
from theory.forecast import estimate

FOCUS={'Wikimedia/all','Reddit/official/validation'}
DRAWS=2000


def band(x):
    return np.quantile(x[1:],[.025,.975],axis=0).tolist()


def audit(masses,s,boot):
    hist,labels=masses[:,:,0],masses[:,:,1:]
    d=hist@s
    observed=np.einsum('j,ijh->ih',s,labels)/d[:,None]
    pool=observed[:,2]+.5*observed[:,1]
    gap=observed[:,2]-pool**2
    out=dict(coverage=float(d[0]),observed=observed[0].tolist(),
             observed_single=float(pool[0]),squared_mean=float(pool[0]**2),
             excess_joint_opposition=float(gap[0]),finite_radius=risk(s),
             min_finite_coverage=float(min(s@Q)))
    if boot:
        out.update(gap_95=band(gap),observed_95=band(observed))
    for name,mat in [('iid',iid(s)),('exchangeable',finite(s))]:
        pred=project(hist@mat/d[:,None])
        tv=np.abs(pred-observed).sum(1)/2
        out[name]=dict(predicted=pred[0].tolist(),tv=float(tv[0]))
        if boot:
            out[name].update(tv_q95=float(np.quantile(tv[1:],.95)),
                             predicted_95=band(pred),
                             joint_opposition_error_95=band(pred[:,2]-observed[:,2]))
    if boot:
        out['exchangeable_minus_iid_tv_95']=band(
            np.abs(project(hist@finite(s)/d[:,None])-observed).sum(1)/2
            -np.abs(project(hist@iid(s)/d[:,None])-observed).sum(1)/2)
    return out


def run(args):
    original=read(args.results/'curve_replay.json')['cohorts']
    rules={'exact':(1.,.4,.1),'finite_2pp':maximin_policy(.02),
           'finite_5pp':maximin_policy(.05),'full':(1.,1.,1.)}
    stats={}
    for key,test,train,held,alpha in rows(args.data,args.dpo,args.packets,args.wiki):
        eligible=[r for r in test if held[r['item']][0]>=2]
        if not eligible:
            continue
        boot=key in FOCUS
        masses=aggregate(prompt_joint(eligible,held),DRAWS if boot else 0)
        hist=masses[0,:,0]
        close(hist,original[key]['histogram'])
        stats[key]={}
        for name,s in rules.items():
            row=audit(masses,s,boot)
            if name in ('exact','full'):
                ref=original[key]['rules'][name]
                close(row['observed'],ref['observed'])
                close(row['iid']['predicted'],ref['predicted'])
            budget={'exact':0,'finite_2pp':2,'finite_5pp':5,'full':100}[name]
            simple=estimate(hist,budget,finite=True)
            close(simple['forecast_0_1_2_opponents'],row['exchangeable']['predicted'])
            close(simple['expected_coverage'],row['coverage'])
            if name=='exact':
                close(row['iid']['predicted'],row['exchangeable']['predicted'])
            stats[key][name]=row
    if set(stats)!=set(original):
        raise ValueError('Cohort mismatch')
    return dict(scope='Post hoc. Squared mean uses observed single-voter opposition. '
                      'It is neither a deployable baseline nor an iid requirement. '
                      'A nonzero gap can reflect heterogeneity or dependent votes. '
                      'Resampling fixes workers and policies, and samples prompts with replacement.',
                units='Probabilities. Intervals use central 95 percent of resamples.',
                policies=rules,draws_per_focus_cohort=DRAWS,focus=sorted(FOCUS),cohorts=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('data','data/acl-selection-replay'),('dpo','data/dpo'),
                         ('packets','data/community-transfer/packets'),('wiki','data/wiki'),
                         ('results','results'),('out','results/opposition.json')]:
        p.add_argument('--'+flag,type=Path,default=ROOT/default)
    args=p.parse_args()
    result=run(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k in sorted(FOCUS):
        for name,r in result['cohorts'][k].items():
            print(k,name,[round(100*v,3) for v in (r['coverage'],r['squared_mean'],r['observed'][2],
                  r['excess_joint_opposition'],*r['gap_95'],r['iid']['tv'],r['exchangeable']['tv'])])

"""Matched-coverage comparison of the exact two-voter rule and widest wins first.

A post hoc selection contrast. The width threshold uses only pre-selection
source frequencies. The target is recomputed separately for each policy.
"""
import argparse
import json
import numpy as np
from pathlib import Path
from curve_replay import ROOT, read, close, rows, prompt_joint, aggregate
from theory.forecast import radius
from theory.exchangeable import radius as ex_radius

SELECTION=np.array([1.,.4,.1])
FOCUS={'Wikimedia/all','Reddit/official/validation'}


def score(p,s):
    weight=p[:,:,0]*s
    d=weight.sum(1)
    prob=(p[:,:,1:]*s[:,:,None]).sum(1)/d[:,None]
    close(prob.sum(1),1)
    return d,prob,prob[:,0]+.5*prob[:,1]


def run(args):
    original=read(args.results/'curve_replay.json')['cohorts']
    all_results={}
    for key,test,train,held,alpha in rows(args.data,args.dpo,args.packets,args.wiki):
        eligible=[r for r in test if held[r['item']][0]>=2]
        if not eligible:
            continue
        draws=2000 if key in FOCUS else 0
        p=aggregate(prompt_joint(eligible,held),draws)
        q=p[:,:,0]
        exact=np.broadcast_to(SELECTION,q.shape)
        d=q@SELECTION
        # Greedy threshold on the source histogram, recomputed within each draw.
        mass=np.minimum(np.maximum(d[:,None]-(q.cumsum(1)-q),0),q)
        width=np.divide(mass,q,out=np.zeros_like(q),where=q>0)
        dw,targets,support=score(p,width)
        de,ref,base=score(p,exact)
        close(dw,de)
        close(de,d)
        close(ref[0],original[key]['rules']['exact']['observed'])
        close(ref[0],SELECTION@p[0,:,1:]/d[0])
        delta=support-base
        record=dict(coverage=d[0],threshold=width[0].tolist(),
                    exact_observed=ref[0].tolist(),threshold_observed=targets[0].tolist(),
                    exact_support=base[0],threshold_support=support[0],
                    support_difference=delta[0],
                    frozen_threshold_radius_iid=radius(width[0]),
                    frozen_threshold_radius_exchangeable=ex_radius(width[0]))
        if draws:
            record['support_difference_95']=np.quantile(delta[1:],[.025,.975]).tolist()
            record['two_object_difference_95']=np.quantile(
                (targets-ref)[1:,2],[.025,.975]).tolist()
        all_results[key]=record
    if set(all_results)!=set(original):
        raise ValueError("Missing coverage comparison")
    return dict(scope="Retrospective. Identical expected coverage, different selected items. "
                      "Point radii evaluate the observed policy held fixed over the model class. "
                      "No conditional guarantees for a data-adaptive policy.",
                uncertainty="2,000 paired prompt draws on the two focus archives. Within "
                            "each draw re-match expected coverage by the source margins alone.",
                cohorts=all_results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in [('data','data/acl-selection-replay'),('dpo','data/dpo'),
                        ('packets','data/community-transfer/packets'),('wiki','data/wiki'),
                        ('results','results'),('out','results/threshold_two.json')]:
        p.add_argument('--'+key,type=Path,default=ROOT/default)
    args=p.parse_args()
    report=run(args)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k in sorted(FOCUS):
        print(k,report['cohorts'][k])

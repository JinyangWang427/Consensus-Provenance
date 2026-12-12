"""Post hoc ablation. Collapse which rule was assigned, but keep the audit flag.

The independent control used in the fixed protocol pools over permutations
within each audited arm. A stronger comparator also pools over arm assignments.
Natural completions do not receive the correction in this ablation.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from math import sqrt
import numpy as np
from mixture import extract, fit, evaluate, TARGET, OLD, ROOT, unpack


def audit(d):
    # Unit artificial E is used only to set q=1-sum(x) in the perspective.
    return replace(d,e=np.ones_like(d.e))


def count(d, spec):
    x=unpack(d,spec['weights'])
    v=(d.R@x)+(d.b@x)**2/spec['full']
    a=evaluate(audit(d),spec)
    assert abs(v.mean()-a['per_item_mse'])<1.e-12
    return a


def collapse(d,mix):
    w={}
    r=0.
    for item in mix:
        k=item['rule']
        w[k]=w.get(k,0.)+item['weight']*(1-item['audit'])
        r+=item['weight']*item['audit']
    return dict(method='pooled',weights=w,full=r)


def analyze(path,data):
    report=json.loads((path/'transfer.json').read_text())
    frozen=json.loads((path/'frozen.json').read_text())
    results={}
    loaded={}
    for name,row in report['sources'].items():
        d=loaded[name]=extract(data,name)
        results[name]={}
        for key,b in row['frontier'].items():
            z=d.subset(OLD) if key.endswith('existing') else d
            opt=fit(audit(z),b['pooled']['limit'],'pooled')
            x=collapse(z,b['independent']['mix'])
            a=b['independent']['calibration']
            control=count(z,x)
            ours=evaluate(z,x)
            assert abs(control['cost_pct']-a['cost_pct'])<1.e-8
            assert ours['rmse_pp']<=control['rmse_pp']+1.e-8<=a['rmse_pp']+2.e-8
            assert (b['pooled']['calibration']['cost_pct']-b['pooled']['cost_gap_pp']
                    <=opt['calibration']['cost_pct']+1.e-7<=a['cost_pct']+opt['cost_gap_pp']+2.e-7)
            results[name][key]=dict(audit_only=opt,independent_mix_cost=a['cost_pct'],
                rmse_pp_on_independent_schedule=dict(independent=a['rmse_pp'],
                    audit_only=control['rmse_pp'],pooled=ours['rmse_pp']))
        vals=results[name]['at_half_all']
        print(name,'at 0.5 pp audit-only cost',vals['audit_only']['calibration']['cost_pct'],
              'fixed-design RMSE',vals['rmse_pp_on_independent_schedule'])
    a,b=loaded['gsm'],loaded['gsm_new']
    post=fit(audit(a),TARGET**2*len(b),'pooled')
    x=collapse(b,frozen['design']['independent']['mix'])
    held=dict(audit_only_calibration=post,audit_only_test=count(b,post),
              pooled_same_schedule=evaluate(b,post),original_independent_mix_audit_only=count(b,x),
              original_independent_mix_pooled=evaluate(b,x))
    return dict(scope='Post hoc stronger comparator. Rates and mixtures selected on full data are hindsight. '
                      'The final replay trains on initial questions using the already known test size.',
                frontier=results,transfer=held)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/maj')
    parser.add_argument('--results',type=Path,default=ROOT/'results/maj')
    a=parser.parse_args()
    (a.results/'combined.json').write_text(json.dumps(analyze(a.results,a.data),indent=2,allow_nan=False)+'\n')

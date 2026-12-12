"""Transport of the certified 58-ballot rule to the original archived worker splits.

Stratified audit draws use replacement over independent records from a
specified distribution. The evaluators integrate each possible binary response.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from flip_audit import close, ROOT, read, recursive
from theory.flip_certificate import policies, posterior, round_p, PRECISION


def tables(priors):
    x=[]
    for a,d,f,s,num in policies(58,'follow',priors['adaptive58']):
        y=2*a+2*d+f-58
        k=a-y
        count,rem=divmod(s,2**y)
        assert min(y,k,d,f)>=0 and rem==0
        x.append([y,k,d,f,count,num/(3*PRECISION)])
    lookup=posterior(priors['fixed65'])
    fixed=np.array([[round_p(lookup(k+j,32-k,1-j))/(3*PRECISION) for k in range(33)]
                    for j in (0,1)])
    return np.asarray(x).T,fixed


def compare(t,g,tab):
    """Allow P(01)=P(10) different from P(11)."""
    y,k,d,f,paths,pred=tab[0]
    weight=paths*(t**y)*((t-g)**k)*(1-2*t+g)**d*(1-t)**f
    v=binom.pmf(np.arange(33),32,2*t-g)
    baseline=v[None,:]*np.array([[1-t],[t]])
    report={}
    for key,w,value in [('adaptive58',weight,pred),('fixed65',baseline,tab[1])]:
        close(w.sum(),1.)
        report[key]=dict(mean=float(np.sum(w*value)),bias=float(np.sum(w*(value-g))),
                         rmse=float(np.sqrt(np.sum(w*(value-g)**2))))
    return report


def run(results):
    priors=read(results/'flip_design.json')['priors']
    priors.update(read(results/'flip_curve_design.json')['priors'])
    tab=tables(priors)
    controls=read(results/'flip_audit.json')['cohorts']
    baseline=read(results/'curve_replay.json')['cohorts']
    out={}
    for key,row in controls.items():
        t,g=row['theta'],row['flip']
        r=compare(t,g,tab)
        q=np.array(row['histogram'])
        c=row['full_joint']
        direct=recursive(t,g,False,cap=58)
        r['early58']=dict(mean=direct[0][-1],bias=direct[0][-1]-g,rmse=np.sqrt(direct[1][-1]))
        if key in baseline:
            split=baseline[key]['rules']['full']['observed'][1]
        else:
            split=.4*q[1]+.6*q[2]
        paired=recursive(c+split/2,c,False,cap=58)
        c_est=q[2]*(.1+1.2*r['adaptive58']['mean'])
        c_var=(1.2*q[2])**2*max(0.,r['adaptive58']['rmse']**2-r['adaptive58']['bias']**2)
        zero=1-(509/512-37*q[1]/320-463*q[2]/640)-.2*q[1]-.3*q[2]
        out[key]=dict(flip=g,defect=2*g-t,conditional=r,full_joint=c,
                      full_joint_rmse=dict(mapped_adaptive58=np.sqrt(c_var+(c_est-c)**2),
                                           all_record_early58=np.sqrt(paired[1][-1]),
                                           original_iid_linear=abs(zero-c)))
    stress=[]
    # Keep P(any objection)=0.6. Move probability between 01/10 and 11.
    for delta in [-.10,-.05,-.025,-.01,0,.01,.025,.05,.10]:
        t=(1.2+delta)/3
        g=(.6+2*delta)/3
        v=recursive(t,g,False,cap=58)[1][-1]
        stress.append(dict(defect=delta,flip=g,early58_rmse=np.sqrt(v),**compare(t,g,tab)))
    return dict(scope='Post hoc sensitivity. Exact expectation over independent records sampled '
                      'with replacement from fixed worker tables. The 58-ballot mapping to full '
                      'joint rejection uses symmetry of all seven positions. The early58 estimator '
                      'directly samples its stated target. All values are fractions.',
                defect='P(11)-P(10) on close panels. Synthetic stress rows hold P(any)=0.6.',
                cohorts=out,stress=stress)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results/flip_shift.json')
    args=p.parse_args()
    args.out.write_text(json.dumps(run(args.results),indent=2,allow_nan=False)+'\n')

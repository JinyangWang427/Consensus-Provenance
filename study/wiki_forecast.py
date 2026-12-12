"""Source-only predictions. Only the separated source file is read."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln,comb

ONE=np.array([1.,1.,.4])
TWO=np.array([1.,.4,.1])
K=np.arange(6)
J=np.minimum(K,5-K)
FOLD=np.eye(3)[J]


def panels(n,y):
    n=np.asarray(n,dtype=int)[:,None]
    y=np.asarray(y,dtype=int)[:,None]
    if (n<5).any() or (y<0).any() or (y>n).any():
        raise ValueError('Invalid source count')
    p=comb(y,K)*comb(n-y,5-K)/comb(n,5)
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-13)
    return p


def fit_beta(p):
    q=(p@FOLD).mean(0)
    j=np.arange(3)
    def loss(x):
        a=np.exp(x)
        return -q@(betaln(j+a,5-j+a)-betaln(a,a))
    sol=minimize_scalar(loss,method='bounded',bounds=(-9,10))
    if not sol.success:
        raise ArithmeticError('Beta-binomial fit failed')
    return float(np.exp(sol.x))


def predictors(a):
    j=np.arange(3)
    v=j/5
    denom=(5+2*a)*(6+2*a)
    return {
        'hidden_two':np.eye(3),
        'winner':np.tile([1.,0.,0.],(3,1)),
        'raw_share':np.stack([(1-v)**2,2*v*(1-v),v*v],axis=1),
        'without_replacement':np.stack([(5-j)*(4-j),2*j*(5-j),j*(j-1)],axis=1)/20,
        'fitted_beta':np.stack([(5-j+a)*(6-j+a),2*(j+a)*(5-j+a),(j+a)*(j+1+a)],axis=1)/denom,
    }


def source(path):
    records=list(map(json.loads,path.read_text().splitlines()))
    if any(set(r)!={'item','split','sample','n','yes','held_n'} for r in records):
        raise ValueError('Unexpected field in source file')
    if len({r['item'] for r in records})!=len(records):
        raise ValueError('Duplicate comments')
    return [r for r in records if r['n']>=5 and r['held_n']>=2 and r['split'] in ('train','test')]


def stats(rows):
    return panels([r['n'] for r in rows],[r['yes'] for r in rows])


def forecast(source_path):
    rows=source(source_path)
    output={}
    for cohort in ['all','blocked','random']:
        def sub(part):
            return [r for r in rows if r['split']==part and (cohort=='all' or r['sample']==cohort)]
        train,test=sub('train'),sub('test')
        a=fit_beta(stats(train))
        q=(stats(test)@FOLD).mean(axis=0)
        cover=float(q@TWO)
        h=q*TWO/cover
        output[cohort]={'fit':len(train),'test':len(test),'a':a,
                        'reserved_ballots':sum(r['held_n'] for r in test),
                        'histogram':q.tolist(),'coverage':cover,
                        'predictions':{name:(h@v).tolist() for name,v in predictors(a).items()},
                        'one_coverage':float(q@ONE),'one_support':float((q[0]+.8*q[1])/(q@ONE))}
    if output['all']['test']!=19995 or output['all']['fit']!=55001:
        raise ValueError('Unexpected eligibility')
    return {'source_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
            'categories':['both support','split','both oppose'],
            'target':'Two reserved people without replacement, conditional on (1,.4,.1) release.',
            'cohorts':output}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(forecast(args.source),allow_nan=False,indent=2)+'\n')

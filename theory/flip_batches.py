"""Two simultaneous batches of additional votes. Standard library verifier."""
import argparse
from collections import Counter
from fractions import Fraction
from math import comb, sqrt
import json
from pathlib import Path

if __package__:
    from .flip_certificate import PRECISION, ROOT, TARGET, posterior, require, round_p, upper
else:
    from flip_certificate import PRECISION, ROOT, TARGET, posterior, require, round_p, upper


def leaves(B,n,threshold=0):
    """Use fresh singles only if the first objection count is below threshold."""
    require(0<n<B,'opening')
    states=Counter()
    for y in range(n+1):
        follow=min(n-y,B-n) if y>=threshold else 0
        fresh=B-n-follow
        for k in range(follow+1):
            for j in range(fresh+1):
                a=y+k+j
                d=follow-k
                f=n-y-follow+fresh-j
                states[a,d,f]+=comb(n,y)*comb(follow,k)*comb(fresh,j)*2**(y+j)
    return states


def estimates(B,schedule,prior):
    n,threshold=schedule
    moments=posterior(prior)
    for (a,d,f),c in leaves(B,n,threshold).items():
        yield a,d,f,c,round_p(moments(a,d,f))


def bound(B,n,prior,threshold=0):
    return upper(B,(n,threshold),prior,enumerate_states=estimates)


def deploy(B,n,prior,request,threshold=0):
    """request(new_count, follow_indices) returns two lists of binary objections.

    Indices are zero-based positions among the original n first votes. For each
    call all requests must be specified together before any answers are used.
    """
    require(0<n<B,'invalid opening')
    def batch(new,ids):
        fresh,again=request(new,list(ids))
        require((len(fresh),len(again))==(new,len(ids)),'invalid batch length')
        require(all(x in (0,1) for row in (fresh,again) for x in row),'nonbinary')
        return list(map(int,fresh)),list(map(int,again))
    initial,_=batch(n,[])
    indices=[i for i,v in enumerate(initial) if v==0][:B-n] if sum(initial)>=threshold else []
    extra,second=batch(B-n-len(indices),indices)
    a=sum(initial)+sum(extra)+sum(second)
    d=len(second)-sum(second)
    f=n-sum(initial)-len(indices)+len(extra)-sum(extra)
    return Fraction(round_p(posterior(prior)(a,d,f)),3*PRECISION)


def verify(design):
    B,n,prior=design['budget'],design['opening'],design['prior']
    threshold=design.get('threshold',0)
    risk=bound(B,n,prior,threshold)
    require(risk<=TARGET,'risk threshold')
    states=leaves(B,n,threshold)
    checked=0
    # Generate one live transcript for every combination of counts, including
    # zero follow-ups and a second batch consisting entirely of follow-ups.
    moments=posterior(prior)
    for y in range(n+1):
        m=min(n-y,B-n) if y>=threshold else 0
        t=B-n-m
        for k in range(m+1):
            for j in range(t+1):
                calls=[]
                def request(new,ids):
                    calls.append((new,ids))
                    if len(calls)==1:
                        return [0]*(n-y)+[1]*y,[]
                    return [0]*(t-j)+[1]*j,[0]*(m-k)+[1]*k
                value=deploy(B,n,prior,request,threshold)
                require(calls==[(n,[]),(t,list(range(m)))],'schedule')
                key=y+k+j,m-k,n-y-m+t-j
                require(key in states,'state')
                require(value==Fraction(round_p(moments(*key)),3*PRECISION),'estimate')
                checked+=1
    return dict(budget=B,opening=n,second=B-n,threshold=threshold,states=len(states),checked=checked,
                upper_mse=str(risk),upper_rmse_pp=100*sqrt(risk))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    cert={'scope':'Feasible two-batch upper bounds only. Same population assumptions as flip_certificate.'}
    for tag in ('54','55','design'):
        info=verify(json.loads((args.results/('flip_batches_'+tag+'.json')).read_text()))
        cert[str(info['budget'])]=info
        print('Two batches:',info['opening'],'+',info['second'],info['upper_rmse_pp'],'pp',info['checked'],'checks')
    if args.out:
        args.out.write_text(json.dumps(cert,indent=2)+'\n')

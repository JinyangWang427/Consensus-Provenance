"""Exact small-budget cross-check using all three margins and six follow-up types.

Run python3 -B theory/flip_small_check.py from the project root. The default
uses the standard library only. Add --float to compare study/flip_minimax.py
as well. This program writes no files.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from math import comb
from pathlib import Path
import sys

from flip_certificate import UNIT, adaptive_lower

ROOT = Path(__file__).resolve().parents[1]


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def raw():
    # Enumerate actual vote arrangements conditioned on total affirmative counts.
    counts = [[[0]*4 for _ in range(3)] for _ in range(4)]
    for bits in product((0,1),repeat=7):
        i = sum(bits)
        if i > 3:
            continue
        k = sum(bits[:5])
        y,z = [int(b != (k>=3)) for b in bits[5:]]
        counts[i][min(k,5-k)][2*y+z] += 1
    return counts


COUNTS = raw()


def conditional(p):
    mass=((1-p)/10,p/2,9*(1-p)/10,p/2)
    ret=[]
    for j in range(3):
        weights=[sum(m*COUNTS[i][j][k]/comb(7,i) for i,m in enumerate(mass)) for k in range(4)]
        q=sum(weights)
        check(q==F([1,3,3][j],7), 'incorrect stratum mass')
        ret.append(tuple(w/q for w in weights))
    check(ret[2]==(1-p,p/3,p/3,p/3), 'incorrect close pair')
    return tuple(ret)


def verify(weights, compare_float):
    ps = tuple(F(i,32) for i in range(33))
    prior = tuple(F(w,sum(weights)) for w in weights)
    laws = [conditional(p) for p in ps]
    first = tuple(tuple(sum(row[j][2:]) for row in laws) for j in range(3))
    second = []
    for j in range(3):
        for y in (0,1):
            branches = [row[j][2*y:2*y+2] for row in laws]
            second.append(tuple(o[1]/sum(o) if sum(o) else F(0) for o in branches))

    @lru_cache(None)
    def descend(post,prob):
        outcomes=[]
        for x in (0,1):
            tmp=tuple(u*(v if x else 1-v) for u,v in zip(post,prob))
            t=sum(tmp)
            if t:
                outcomes.append((x,t,tuple(w/t for w in tmp)))
        return outcomes

    @lru_cache(None)
    def V(b,post,pending):
        # Allow stopping early, starting any margin, or finishing any
        # outstanding record, including one whose first vote was an objection.
        mean=sum(w*p for w,p in zip(post,ps))
        best=sum(w*(p-mean)**2 for w,p in zip(post,ps))/9
        if not b or not best:
            return best
        for j,prob in enumerate(first):
            action=F(0)
            for y,chance,successor in descend(post,prob):
                n=list(pending)
                n[2*j+y]+=1
                action+=chance*V(b-1,successor,tuple(n))
            best=min(best,action)
        for label,count in enumerate(pending):
            if count:
                n=list(pending)
                n[label]-=1
                action=sum(chance*V(b-1,successor,tuple(n))
                           for z,chance,successor in descend(post,second[label]))
                best=min(best,action)
        return best

    largest = 0.
    if compare_float:
        sys.path.insert(0,str(ROOT/'study'))
        import numpy as np
        from flip_minimax import dynamic_bayes
    for B in range(2,8):
        actual = V(B,prior,(0,)*6)
        low,_ = adaptive_lower(B,weights)
        # Each leaf is rounded down by <1 integer tick. Each Bellman action
        # has nonnegative coefficients summing to at most three. Taking a
        # minimum cannot amplify the maximum absolute downward error.
        tolerance = F(3**B, UNIT*sum(weights)*96**(B+2))
        check(0 <= actual-low < tolerance, ('integer lower bound',B))
        if compare_float:
            test = dynamic_bayes(B,np.array(ps,float),np.array(prior,float))
            largest = max(largest,abs(test-float(actual)))
            check(largest < 1.e-14, ('floating Bellman recursion',B))
    states = V.cache_info().currsize
    V.cache_clear()
    descend.cache_clear()
    return states, largest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--float',action='store_true',dest='compare_float')
    args = parser.parse_args()
    saved = json.loads((ROOT/'results/flip_design.json').read_text())['priors']
    for name,weights in [('uniform',[1]*33), ('adaptive54',saved['adaptive54'])]:
        states,largest = verify(weights,args.compare_float)
        print(f'{name} verified for B=2 through 7 across {states} posterior states.')
        if args.compare_float:
            print(f'Largest absolute floating MSE difference {largest:.3g}.')

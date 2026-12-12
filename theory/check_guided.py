"""Directly enumerate both parity laws in the signed-count appendix.

This check is independent of panel aggregation and requires only the standard
library. Verify all 64 deterministic signed acceptance rules and a family of
randomized rules for the two possible close winners.
"""
from fractions import Fraction as F
from itertools import product


def enumerate_six(parity, accept):
    observed = [0]*6
    mass, hits = F(0), F(0)
    for votes in product((0, 1), repeat=6):
        if sum(votes)%2 != parity:
            continue
        k = sum(votes[:5])
        observed[k] += 1
        mass += accept[k]
        if (k >= 3) == votes[5]:
            hits += accept[k]
    return observed, mass/32, hits/32


def check(accept):
    a, d, h = enumerate_six(0, accept)
    b, d2, h2 = enumerate_six(1, accept)
    if a!=b or a!=[1,5,10,10,5,1] or d!=d2:
        raise AssertionError('Mismatched source histograms')
    difference = sum(x*y for x,y in zip(accept, (1,-5,10,10,-5,1)))
    if h-h2 != difference/32:
        raise AssertionError('Signed-count functional mismatch')
    return d, h, h2


if __name__=='__main__':
    for s in product([F(0), F(1)], repeat=6):
        check(s)
    for i,j in product(range(11), repeat=2):
        d, h, h2 = check([1,1,F(i,10),F(j,10),1,1])
        if (h==h2) != (i+j==8):
            raise AssertionError('Wrong close-vote identification criterion')
    if check([1,1,0,1,1,1]) != (F(22,32), F(12,32), F(10,32)):
        raise AssertionError('Unthinned heuristic mismatch')
    if check([1,1,0,F(4,5),1,1]) != (F(20,32), F(10,32), F(10,32)):
        raise AssertionError('Guided rule mismatch')
    print('Passed 64 deterministic and 121 randomized-grid parity comparisons.')

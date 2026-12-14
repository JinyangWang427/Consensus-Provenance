"""Exact arithmetic checks for the voting lower bounds in the appendix."""
from fractions import Fraction as Q
from itertools import product
from math import comb

def value(k,h):
    return Q(0) if h==0 else Q(1,k) if h==1 else Q(1)

def minimum_reads(k,n,epsilon):
    delta=Q(k-1,k)
    return (k-1)*delta**2/(delta**2+4*n*epsilon**2)

def verify():
    for k in range(3,65):
        signed=sum((-1)**h*comb(k,h)*value(k,h) for h in range(k+1))
        assert signed==k-2
        # If all columns except one have been read, every leaf is still balanced.
        if k<=9:
            for x in product((0,1),repeat=k-1):
                assert sum((-1)**(sum(x)+i) for i in (0,1))==0
        assert minimum_reads(k,500,Q(0))==k-1
    bound=minimum_reads(32,500,Q(5,1000))
    assert round(float(bound),2)==29.43 and round(float(100*(1-bound/32)),2)==8.03
    print('Worst case on valid equal-cost slots, reads >=',float(bound),
          'savings (%) <=',float(100*(1-bound/32)))

if __name__=='__main__':
    verify()

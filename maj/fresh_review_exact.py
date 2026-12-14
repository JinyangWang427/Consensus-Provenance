"""Independent exact audit of first-hit probabilities and unread token costs.

Group all unordered subsets of *valid* slots by their count partition. Count
safe orders of each such subset. At a first hit its final valid slot must
belong to its unique leader. Insert invalid calls in the gaps before this
slot and permute the rest arbitrarily. Count the negative screen separately
after checking that all valid slots of its prefix survive. This implementation
requires a constant grade within each answer class, verified on ingestion.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import permutations
from math import comb, factorial, perm

RULES=('veto4','veto5','combined','asc90','asc95','f2r')


@cache
def trigger(rule,a,b):
    if rule=='f2r':
        return a>=2
    if rule.startswith('asc'):
        # The Beta(a+1,b+1) CDF at .5 equals a binomial upper tail.
        t=a+b+1
        return 100*sum(comb(t,j) for j in range(a+1,t+1)) <= (100-int(rule[-2:]))*2**t
    d=3 if rule=='combined' else int(rule[-1])
    return b<d and a>=b+d


def drop(h,i):
    return tuple(sorted(h[:i]+h[i+1:]+((h[i]-1,) if h[i]>1 else ()),reverse=True))


@cache
def survive(rule,h):
    """Number of permutations of these distinct valid slots avoiding a hit."""
    if not h:
        return 1
    a,b=h[0],h[1] if len(h)>1 else 0
    if trigger(rule,a,b):
        return 0
    return sum(v*survive(rule,drop(h,i)) for i,v in enumerate(h))


@cache
def gaps(k,m,t,limit,screen):
    # A hit may occur at t+j with j invalids before the final valid vote.
    # At the grade screen there is no constraint on the final slot.
    ways=invalid=unused=0
    for j in range(min(m,limit-t)+1):
        if screen and j!=limit-t:
            continue
        count=comb(t+j if screen else t+j-1,j)*factorial(k-t-j)
        ways+=count*perm(m,j)
        unused+=count*perm(m,j)*(k-t-j)
        if m>j:
            invalid+=count*perm(m-1,j)
    return ways,invalid,unused


def subsets(classes):
    # Each summary stores number of subsets, total selected fee, grade sum
    # for the leading class, subset count and fee with no positive grades.
    states={():[1,0,0,1,0]}
    for n,g,cost in classes:
        new=defaultdict(lambda:[0]*5)
        for h,(cnt,fee,win,zero,zfee) in states.items():
            for r in range(n+1):
                mult=comb(n,r)
                price=cost*comb(n-1,r-1) if r else 0
                hist=tuple(sorted(h+(r,),reverse=True)) if r else h
                out=new[hist]
                out[0]+=cnt*mult
                out[1]+=fee*mult+cnt*price
                # A tie cannot trigger, so an arbitrary tied leader suffices.
                out[2]+=(g*cnt if r and (not h or r>h[0]) else win)*mult
                if not (r and g):
                    out[3]+=zero*mult
                    out[4]+=zfee*mult+zero*price
        states=new
    assert sum(v[0] for v in states.values())==2**sum(x[0] for x in classes)
    return states


def key(rows):
    bank={}
    m=missing=0
    for vote,g,c in rows:
        assert g in (0,1) and c>0
        if vote==-1:
            assert not g
            m+=1
            missing+=c
            continue
        x=bank.setdefault(vote,[0,int(g),0])
        assert x[1]==g
        x[0]+=1
        x[2]+=c
    return tuple(sorted(map(tuple,bank.values()),reverse=True)),m,missing


@cache
def calculate(classes,m,missing,checkpoint=16):
    """Return target and counts of early exits, positive exits, fees and calls saved."""
    k=sum(v[0] for v in classes)+m
    valid_cost=sum(v[2] for v in classes)
    den=factorial(k)
    winners=[g for n,g,c in classes if n==classes[0][0]]
    target=Q(sum(winners),len(winners)) if winners else Q(0)
    results={rule:[0]*4 for rule in RULES}
    for h,(cnt,fee,win,zero,zfee) in subsets(classes).items():
        t=sum(h)
        if t==k:
            continue
        if h:
            a,b=h[0],h[1] if len(h)>1 else 0
            for rule in RULES:
                limit=checkpoint if rule=='combined' else k-1
                if t>limit or not trigger(rule,a,b) or a==b:
                    continue
                valid=a*survive(rule,drop(h,0))
                if valid:
                    ways,invalid,unused=gaps(k,m,t,limit,False)
                    out=results[rule]
                    out[0]+=valid*ways*cnt
                    out[1]+=valid*ways*win
                    out[2]+=valid*((valid_cost*cnt-fee)*ways+cnt*missing*invalid)
                    out[3]+=valid*unused*cnt
        if zero and t<=checkpoint<=t+m:
            live=survive('combined',h)
            ways,invalid,unused=gaps(k,m,t,checkpoint,True)
            out=results['combined']
            out[0]+=live*ways*zero
            out[2]+=live*((valid_cost*zero-zfee)*ways+zero*missing*invalid)
            out[3]+=live*unused*zero
    for rule,(early,positive,saved,calls) in results.items():
        assert 0<=positive<=early<=den
        assert 0<=saved<=den*(missing+valid_cost) and 0<=calls<k*den
        if rule in ('veto4','veto5','combined') and early==den:
            assert positive==target*den
    return target,{r:tuple(Q(v,den) for v in a) for r,a in results.items()}


def test():
    # Exhaustively check small panels, including a hit at a checkpoint,
    # nonuniform fees, identical answer labels and abstentions.
    a,b,c,d=(1,1,1),(2,0,3),(3,0,4),(-1,0,6)
    for rows,L in [((a,a,a,a,b,b,d),4), ((b,b,b,b,b,a,d),5),
                   ((a,a,b,b,c,c,d),3), ((d,d,d,d),3)]:
        _,result=calculate(*key(rows),L)
        for rule,expected in result.items():
            total=[0]*4
            for order in permutations(rows):
                tally=defaultdict(int)
                good=0
                for i,(v,g,_) in enumerate(order[:-1],1):
                    good+=g
                    if v!=-1:
                        tally[v]+=1
                    x,y=sorted([0,0,*tally.values()],reverse=True)[:2]
                    hit=trigger(rule,x,y)
                    if not hit and not (rule=='combined' and i==L and not good):
                        if rule=='combined' and i==L:
                            break
                        continue
                    total[0]+=1
                    total[1]+=g if hit else 0
                    total[2]+=sum(f for _,_,f in order[i:])
                    total[3]+=len(order)-i
                    break
            assert expected==tuple(Q(v,factorial(len(order))) for v in total), (rule,total,expected)


if __name__=='__main__':
    test()
    print('Exhaustive subset checks passed')

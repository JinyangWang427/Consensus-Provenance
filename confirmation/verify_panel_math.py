"""Check the finite-panel integrator and the two binary inequalities against independent enumeration."""
from itertools import combinations,product
import math
import numpy as np
from panel_size import GRADES, event_counts


def brute(votes):
    total=np.zeros((4,2)); panels=list(combinations(range(len(votes)),5))
    for panel in panels:
        rest=[v for i,v in enumerate(votes) if i not in panel]
        triples=list(combinations(panel,3))
        spans=[max(votes[i] for i in t)-min(votes[i] for i in t) for t in triples]
        closest=[t for t,span in zip(triples,spans) if span==min(spans)]
        for m,ts in enumerate([triples,closest]):
            for t in ts:
                signs={np.sign(votes[i]) for i in t}
                if len(signs)!=1 or 0 in signs:continue
                sign=next(iter(signs)); w=1/len(ts)/len(panels)
                hit=sum(np.sign(x)==sign for x in rest)/len(rest)
                total[m]+=np.array([1,hit])*w
                if m==1:
                    dest=2 if all(np.sign(votes[i])==sign for i in panel) else 3
                    total[dest]+=np.array([1,hit])*w
    return total


def binary(p):
    conditional=np.zeros(3)
    for ballot in product([0,1], repeat=6):
        mass=p**sum(ballot)*(1-p)**(6-sum(ballot))
        panel=ballot[:5]; outside=ballot[5]
        conditional[0]+=mass*((sum(panel[:3])>=2)==outside)
        conditional[1]+=mass*((sum(panel)>=3)==outside)
        conditional[2]+=mass*(len(set(panel[:3]))==1 and panel[0]==outside)
    u=p**3+(1-p)**3
    assert np.isclose(conditional[1]-conditional[0],3*p*p*(1-p)**2*(2*p-1)**2)
    assert np.isclose(conditional[2]-u*conditional[1],9*p**3*(1-p)**3*(2*p-1)**2)


if __name__=="__main__":
    for v in [[-2,-1,-1,0,1,2,2],[-1,-1,-1,-1,1,1,1],[1]*7,[-2,-2,0,1,1,2]]:
        weights,_=event_counts(tuple(v.count(g) for g in GRADES),None)
        np.testing.assert_allclose(weights,brute(v),atol=1e-11)
    for p in np.linspace(0,1,21):binary(p)
    print("Exact finite panels and binary probability identities verified.")

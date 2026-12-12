"""Fixed policies for five source and two additional jointly exchangeable ballots.

Rows index the number of dissenters in the initial five. Columns index the
minority size among all seven. No conditional independence is required.
"""
import numpy as np

Q=np.array([[21,6,1,0],[0,15,10,3],[0,0,10,18]],float)/21
V=np.array([-1,5,-9,5],float)


def masses(policy):
    x,y,w=map(float,policy)
    if min(x,y,w)<0 or max(x,y,w)>1 or x+y+w<=0:
        raise ValueError('Invalid retention probabilities')
    return np.array([[21*x,15*y,10*w,0],[0,6*x,10*y,12*w],[0,0,x,3*y+6*w]],float)/21


def radius(policy):
    # The two normalized parts of V have identical margins.
    return float(np.max(np.abs(masses(policy)@V))/(policy@Q@np.abs(V)))


def decoder(policy):
    # A linear estimator attaining the best uniform TV risk. The correction
    # changes each column by no more than the minimax radius times coverage.
    g=masses(policy)
    d=policy@Q
    delta=(g@V)/(d@np.abs(V))
    corrected=g-np.outer(delta,np.sign(V)*d)
    c=np.linalg.solve(Q[:,:3].T,corrected[:,:3].T)
    np.testing.assert_allclose(c.T@Q,corrected,atol=1e-13,rtol=0)
    np.testing.assert_allclose(c.sum(1),policy,atol=1e-13,rtol=0)
    return c


def maximin_policy(budget):
    """Maximize the minimum coverage over seven-person vote compositions."""
    if not np.isfinite(budget) or budget<0:
        raise ValueError("TV budget must be finite and nonnegative")
    if budget>=3/35:
        return (1.,1.,1.)
    a=20*budget
    if a < 4/3:
        y,w=(16-a)/(40-15*a),(4+6*a)/(40-15*a)
    elif a < 40/29:
        y,w=(160+9*a)/(400-165*a),(40+46*a)/(400-165*a)
    else:
        y,w=1.,(4*a-2)/(10-3*a)
    return 1.,min(y,1.),min(w,1.)


if __name__=="__main__":
    from scipy.optimize import linprog
    # Independent maximin LP, in variables x,y,w and a coverage floor.
    # Impose the norm bound via the two populations with common margins.
    t=np.stack([masses(p)@V for p in np.eye(3)],axis=1)
    num=0
    for b in np.r_[np.linspace(0,.09,301),1/15,2/29,3/35]:
        mat=np.vstack([t,-t])-b*(Q@np.abs(V))
        constraints=np.vstack([np.c_[mat,np.zeros(6)],np.c_[-Q.T,np.ones(4)]])
        opt=linprog([0,0,0,-1],A_ub=constraints,b_ub=np.zeros(10),
                    bounds=(0,1),method="highs")
        s=maximin_policy(b)
        if not opt.success or radius(s)>b+1e-12:
            raise AssertionError((s,b,opt.message))
        np.testing.assert_allclose(min(s@Q),-opt.fun,atol=1e-9,rtol=0)
        decoder(s)
        num+=1
    print(num,"exchangeability maximin LP checks passed")

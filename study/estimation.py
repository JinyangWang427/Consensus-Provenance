"""Probability of a new voter's agreement with a published majority."""
from functools import lru_cache
from math import comb, sqrt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln


@lru_cache(maxsize=None)
def panel_draws(total, yes, n):
    """Exact law of the number of yes votes among n distinct source voters."""
    if n > total or yes < 0 or yes > total or n%2==0:
        raise ValueError('Need an odd panel and valid counts')
    weights=np.array([comb(yes,k)*comb(total-yes,n-k) for k in range(n+1)], float)/comb(total,n)
    if not np.isclose(sum(weights),1):
        raise ArithmeticError('Panel law is not normalized')
    return weights


def margin_statistics(source, n, audit=None):
    total,yes=source
    weights=panel_draws(total,yes,n)
    k=np.arange(n+1)
    minority=np.minimum(k,n-k)
    hist=np.bincount(minority, weights=weights)
    if audit is None:
        if total<=n: raise ValueError('No outside vote')
        prob=np.clip((yes-k)/(total-n),0.,1.)
    else:
        prob=audit[1]/audit[0]
    supports=np.where(k>n//2,prob,1-prob)
    hits=np.bincount(minority,weights=weights*supports)
    return hist,hits


def source_hist(source,n):
    w=panel_draws(*source,n)
    return w[:n//2+1]+w[:n//2:-1]


def analytic_rules(n):
    minority=np.arange(n//2+1)
    share=1-minority/n
    loo=share.copy()
    # Leaving out a majority voter at the closest split leaves a tie.
    loo[-1]=share[-1]/2
    rules={'within_panel':share, 'leave_one_out':loo}
    if n==3:
        rules['minimax_counts']=np.array([33/32,33/32-2/3])
    elif n==5:
        rules['loo_corrected']=loo+1/72
        rules['minimax_counts']=509/512-np.array([0,37/320,463/640])
        z=(7-sqrt(13))/36
        delta_close=.5*z*(1-3*z)*(1-4*z)
        z=(sqrt(661)-11)/108
        delta_all=(5*z-11*z*z-36*z**3)/6
        rules['one_bit_close']=np.array([1,1,.2])-delta_close
        rules['one_bit_all']=np.array([1,7/15,7/15])+delta_all
    else:raise ValueError(n)
    return rules


def beta_binomial(n, frequencies):
    j=np.arange(n//2+1)
    def objective(log_a):
        a=np.exp(log_a)
        return -(frequencies @ (betaln(a+j,a+n-j)-betaln(a,a)))
    a=np.exp(minimize_scalar(objective,bounds=(-9,10),method='bounded').x)
    return (n-j+a)/(n+2*a)


def moment_interval(hist):
    """Sharp iid interval for an exactly known distribution of five-vote margins."""
    h=np.asarray(hist)
    m2=h[2]/10
    m1=h[1]/5+3*m2
    b=.25
    if m1 < -1e-12 or m1>b+1e-12 or m2<m1*m1-1e-12 or m2>b*m1+1e-12:
        return None
    if m1<1e-14:return [1.,1.]
    if b-m1<1e-14:return [.5,.5]
    lo=m2*m2/m1
    hi=b*m2-(b*m1-m2)**2/(b-m1)
    return [1-m1-m2-12*hi,1-m1-m2-12*lo]

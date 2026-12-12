"""Forecast aggregate dissent from a publisher's pre-selection counts.

Example: python3 theory/forecast.py 60 30 10 --budget-pp 0.25
Uses the uniform TV bound for a mixture of iid votes. This is a bound on
population identification error, excluding finite sample uncertainty and shift.
"""
import argparse
import json
import math
import numpy as np
if __package__:
    from .curve_decoder import decoder
else:
    from curve_decoder import decoder


def policy(t):
    if not 0 <= t <= 12:
        raise ValueError("Policy index must be in [0,12]")
    if t <= 8:
        return (1, .4+.075*t, .1+.0625*t)
    return (1, 1, (t-2)/10)


def radius(s):
    x,y,w=s
    a=-2*x+10*y-20*w
    b=5*x-15*y+10*w
    t=max(abs(a)+abs(b),2*abs(b))
    f=(x+5*y+10*w)/16
    h=math.sqrt(x)+math.sqrt(f)
    return t/128/(h+math.sqrt(h*h-b/16))**2


def for_budget(limit):
    if not math.isfinite(limit) or limit<0:
        raise ValueError("The error budget must be finite and nonnegative")
    if limit>=3/512:
        return 12.
    if limit==0:
        return 0.
    lo,hi=0.,12.
    for _ in range(60):
        mid=(lo+hi)/2
        if radius(policy(mid))<=limit:
            lo=mid
        else:
            hi=mid
    return lo


def project(v):
    v=np.asarray(v)
    u=np.sort(v)[::-1]
    tau=np.max((np.cumsum(u)-1)/np.arange(1,len(u)+1))
    return np.maximum(0,v-tau)


def estimate(hist,budget_pp):
    q=np.asarray(hist,dtype=float)
    if q.shape!=(3,) or not np.isfinite(q).all() or min(q)<0 or not 0<sum(q)<math.inf:
        raise ValueError("Supply three finite nonnegative counts with positive sum")
    q=q/q.sum()
    s=policy(for_budget(budget_pp/100))
    raw=q@decoder(s)/(q@s)
    m1=.2*q[1]+.3*q[2]
    m2=.1*q[2]
    return dict(policy_50_41_32=s, expected_coverage=float(q@s),
                forecast_0_1_2_opponents=project(raw).tolist(),
                simplex_adjusted=bool(min(raw)<-1e-12),
                empirical_histogram_compatible_with_iid=bool(m1*m1-1e-12<=m2<=.25*m1+1e-12),
                worst_population_tv_pp=100*radius(s),
                scope="Population approximation under conditionally iid voters. "
                      "The bound excludes sampling error and population shift. "
                      "Forecast over retained items only, never per example.")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("histogram",type=float,nargs=3,metavar="count",
                    help="Original 5-0, 4-1, 3-2 panel counts in that order")
    ap.add_argument("--budget-pp",type=float,default=300/512,
                    help="TV budget in percentage points, 0 for exact, default keeps all")
    args=ap.parse_args()
    print(json.dumps(estimate(args.histogram,args.budget_pp),indent=2))

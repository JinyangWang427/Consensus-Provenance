"""Forecast aggregate dissent from a publisher's pre-selection counts.

Example: python3 theory/forecast.py 60 30 10 --budget-pp 0.25
By default assume a mixture of iid votes. Use --exchangeable for arbitrary
exchangeable seven-vote populations. Both bounds exclude sampling error and shift.
"""
import argparse
import json
import math
import numpy as np
if __package__:
    from .curve_decoder import decoder
    from . import exchangeable
else:
    from curve_decoder import decoder
    import exchangeable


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


def histogram(hist):
    q=np.asarray(hist,dtype=float)
    if q.shape!=(3,) or not np.isfinite(q).all() or min(q)<0 or not 0<sum(q)<math.inf:
        raise ValueError("Supply three finite nonnegative counts with positive sum")
    return q/q.sum()


def only_joint(hist):
    """Predict only joint rejection for the iid maximum-coverage exact rule."""
    q = histogram(hist)
    s = (1., .6, 0.)
    d = float(q@s)
    if d<=0:
        raise ValueError("The selected population is empty for the supplied histogram")
    raw = float(q[2]/(10*d))
    return dict(policy_50_41_32=s, expected_coverage=d,
                forecast_joint_objections=min(1.,raw), clipped=raw>1.,
                scope="Joint objections on retained records only. This requires the original "
                      "3-2 count and gives no split prediction. Identification holds with "
                      "exchangeability. Coverage is maximal under conditional iid voting. "
                      "Empirical error can arise from sampling and shifts.")


def estimate(hist,budget_pp,*,finite=False):
    q = histogram(hist)
    if finite:
        s=exchangeable.maximin_policy(budget_pp/100)
        matrix,bound=exchangeable.decoder(s),exchangeable.radius(s)
        scope="Maximize minimum coverage under seven exchangeable votes. "
    else:
        s=policy(for_budget(budget_pp/100))
        matrix,bound=decoder(s),radius(s)
        scope="Maximize coverage under conditionally iid votes. "
    raw=q@matrix/(q@s)
    m1=.2*q[1]+.3*q[2]
    m2=.1*q[2]
    return dict(policy_50_41_32=s, expected_coverage=float(q@s),
                forecast_0_1_2_opponents=project(raw).tolist(),
                simplex_adjusted=bool(min(raw)<-1e-12),
                empirical_histogram_compatible_with_iid=bool(m1*m1-1e-12<=m2<=.25*m1+1e-12),
                worst_population_tv_pp=100*bound,
                scope=scope+"The bound excludes sampling error and population shift. "
                      "Forecast over retained items only, never per example.")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("histogram",type=float,nargs=3,metavar="count",
                    help="Original 5-0, 4-1, 3-2 panel counts in that order")
    ap.add_argument("--budget-pp",type=float,default=None,
                    help="TV budget in percentage points, 0 for exact, default keeps all")
    ap.add_argument("--exchangeable",action="store_true",
                    help="Maximize worst-case coverage with exchangeable voters")
    ap.add_argument("--joint-only",action="store_true",
                    help="Use the exact joint-objection policy (1, .6, 0), with original counts")
    args=ap.parse_args()
    if args.joint_only:
        if args.budget_pp is not None or args.exchangeable:
            ap.error("Use --joint-only alone. Other flags control the full distribution.")
        print(json.dumps(only_joint(args.histogram),indent=2))
        raise SystemExit
    if args.budget_pp is None:
        args.budget_pp=100
    print(json.dumps(estimate(args.histogram,args.budget_pp,finite=args.exchangeable),indent=2))

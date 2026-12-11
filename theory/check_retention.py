"""Independent finite-exchangeability enumeration and retention-frontier linear programs."""
import argparse
from fractions import Fraction as F
from math import comb
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


def check():
    rng=np.random.default_rng(893641)
    cases=lp_cases=judge_cases=bias_cases=0
    gap=0.
    for n in range(3,18,2):
        m=(n-1)//2
        gate=[F(1) for _ in range(m)]+[F(m,n)]
        decoder=[F(n-j,n) for j in range(m)]+[F(0)]
        # Any exchangeable (n+1)-tuple is a mixture of these fixed-total urns.
        for total_yes in range(n+2):
            forecast=observed=F(0)
            for outside in (0,1):
                prob=F(total_yes if outside else n+1-total_yes,n+1)
                if not prob:continue
                yes=total_yes-outside
                j=min(yes,n-yes)
                observed+=prob*gate[j]*int((yes>m)==outside)
                forecast+=prob*gate[j]*decoder[j]
            if observed!=forecast:raise AssertionError((n,total_yes))
            for fixed in (0,1):
                hidden=external=F(0)
                for outside in (0,1):
                    prob=F(total_yes if outside else n+1-total_yes,n+1)
                    if not prob:continue
                    yes=total_yes-outside
                    j=min(yes,n-yes)
                    decode=decoder[j] if (yes>m)==bool(fixed) else 1-decoder[j]
                    hidden+=prob*gate[j]*decode
                    external+=prob*gate[j]*int(outside==fixed)
                if hidden!=external:raise AssertionError(('fixed',n,total_yes,fixed))
                judge_cases+=1
            cases+=1
        for u in map(lambda a:F(a,12),range(1,12)):
            bias=F(0)
            for k in range(n+1):
                prob=comb(n,k)*u**k*(1-u)**(n-k)
                bias+=prob*gate[min(k,n-k)]*(F(k,n)-u)
            formula=F(m,n)*comb(2*m,m)*(u*(1-u))**m*(2*u-1)
            if formula!=bias:raise AssertionError(('raw-bias',n,u))
            bias_cases+=1
        coefficient=np.array([2*(-1)**(m+1-j)*comb(n,j) for j in range(m+1)],float)
        for _ in range(12):
            p=rng.uniform(size=5)
            h=np.array([np.mean(comb(n,j)*(p**j*(1-p)**(n-j)+(1-p)**j*p**(n-j))) for j in range(m+1)])
            for t in (m/n,(1+m/n)/2,1.):
                rule=np.ones(m+1);rule[-1]=t
                allowance=2*comb(n,m)*(t-m/n)
                lp=linprog(-h,A_ub=np.stack([coefficient,-coefficient]),b_ub=[allowance]*2,
                           bounds=[(0,1)]*(m+1),method='highs')
                if not lp.success:raise ArithmeticError(lp.message)
                gap=max(gap,abs(-lp.fun-rule@h))
                lp_cases+=1
    if gap>1e-8:raise AssertionError(gap)
    return {'odd_panel_sizes':list(range(3,18,2)),'fixed_total_cases_exact_fraction':cases,
            'fixed_judge_finite_cases_exact_fraction':judge_cases,'raw_grade_bias_exact_fraction_cases':bias_cases,
            'independent_unrestricted_margin_rule_linear_programs':lp_cases,'max_LP_objective_discrepancy':gap}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(check(),indent=2)+'\n')

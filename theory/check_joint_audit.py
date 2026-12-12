"""Exact urn checks and independent coverage LPs for Appendix 'Joint audit'.

python -B theory/check_joint_audit.py --out results/joint_audit.json
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def urns(s):
    """Joint probabilities on each extreme exchangeable law, in exact arithmetic."""
    n = len(s)-1
    hist, judge, majority = [], [], []
    for total in range(n+2):
        row = [F(0)]*(n+1)
        gj = gm = F(0)
        for y, count in ((1, total), (0, n+1-total)):
            if count:
                k = total-y
                row[k] = F(count, n+1)
                joint = row[k]*s[k]
                gj += joint*y
                gm += joint*int((k > n//2) == y)
        hist.append(row)
        judge.append(gj)
        majority.append(gm)
    return hist, judge, majority


def dot(a, b):
    return sum(x*y for x,y in zip(a, b, strict=True))


def weights(hist, target):
    """Solve H^T c = target from the urn rows, independently of the t formula."""
    c = []
    for k,row in enumerate(hist[:-1]):
        residual = target[k] - (row[k-1]*c[-1] if k else 0)
        c.append(residual/row[k])
    return c if all(dot(h,c)==g for h,g in zip(hist,target,strict=True)) else None


def verify(s):
    n = len(s)-1
    m = n//2
    hist, judge, majority = urns(s)
    c = weights(hist, judge)
    b = weights(hist, majority)
    coef = [(-1)**j * comb(n,j) for j in range(n+1)]
    check((c is not None)==(dot(coef,s)==0), 'fixed judge condition')
    check((b is not None)==(sum(coef[j]*(s[j]+s[n-j]) for j in range(m+1))==0),
          'majority condition')
    if c is not None:
        t = [s[0]]
        for j in range(1,n):
            t.append((n*s[j]-j*t[j-1])/(n-j))
        check(t[-1]==s[-1], 'boundary')
        check(c==[F(j,n)*t[j-1] for j in range(n+1)], 'hidden coefficients')
        check((b is not None)==(t[m]==0), 'central coefficient')
        check(all(0<=u<=v for u,v in zip(c,s))==(min(t)>=0), 'probability grades')
        if b is not None:
            check(b==[c[j] if j>m else s[j]-c[j] for j in range(n+1)], 'majority grade')
    return c, b


def exact_cases():
    binary = grid = symmetric = 0
    for n in (3,5,7):
        for s in product((F(0),F(1)), repeat=n+1):
            verify(s)
            binary += 1
    for n in range(3,18,2):
        m = n//2
        a = F(m,n)
        # Test both constraints independently, including their single intersection.
        values = sorted({F(0),a/2,a,2*a,F(1)})
        for low,high in product(values,repeat=2):
            s = [F(1)]*m + [low,high] + [F(1)]*m
            c,b = verify(s)
            check((c is not None)==(low==high), 'equal close rates')
            check((b is not None)==(low+high==2*a), 'sum of close rates')
            if low==high:
                if low:
                    grades = [v/p for v,p in zip(c,s)]
                    expected = [F(k,n) for k in range(n+1)]
                    expected[m:m+2] = [a/low,1-a/low]
                    check(grades==expected and (min(grades)>=0)==(low>=a), 'close grade')
                else:
                    check(c[m]!=0 and s[m]==0, 'missing close mass')
                symmetric += 1
            grid += 1
    return {'all_binary_rules_n_3_5_7':binary, 'wide_preserving_cases_n_3_to_17':grid,
            'symmetric_cases_including_zero':symmetric}


def parity():
    """Enumerate all strings without the analytical joint-mass formula."""
    result = {}
    for parity_value, name in enumerate(('even','odd')):
        hist = [0]*6
        coverage = judge = majority = F(0)
        for ballots in product((0,1),repeat=6):
            if sum(ballots)%2!=parity_value:
                continue
            k,y = sum(ballots[:-1]),ballots[-1]
            hist[k] += 1
            mass = [1,1,0,F(4,5),1,1][k]*F(1,32)
            coverage += mass
            judge += mass*y
            majority += mass*int((k>=3)==y)
        check(hist==[1,5,10,10,5,1] and coverage==F(20,32), 'parity histogram and coverage')
        check(majority==F(10,32) and judge==F(14-8*parity_value,32),'parity agreement')
        result[name] = {'source_counts_of_32':hist, 'coverage':str(coverage),
                        'majority_support':str(majority/coverage), 'judge_support':str(judge/coverage)}
    return result


def lp_system():
    """Directly constrain joint masses on all seven urns, with bounded grades.

    The LP variables are acceptance probabilities s, joint judge grades c,
    and joint majority grades b. Each grade is between zero and s.
    """
    eq = []
    for t in range(7):
        h = np.zeros(6)
        fixed = np.zeros(6)
        winner = np.zeros(6)
        for y,count in ((0,6-t),(1,t)):
            if count:
                k = t-y
                h[k] = count
                fixed[k] = count*y
                winner[k] = count*int((k>2)==y)
        eq.extend([np.r_[fixed,-h,np.zeros(6)], np.r_[winner,np.zeros(6),-h]])
    ub = np.column_stack((-np.tile(np.eye(6),(2,1)), np.eye(12)))
    return dict(A_eq=np.array(eq), b_eq=np.zeros(len(eq)), A_ub=ub,
                b_ub=np.zeros(len(ub)), bounds=(0,1), method='highs')


def optimum(h,system):
    check(len(h)==6 and min(h)>=0 and abs(sum(h)-1)<1e-12, 'invalid histogram')
    y = linprog(np.r_[-h,np.zeros(12)],**system)
    if not y.success:
        raise ArithmeticError(y.message)
    baseline = float(h @ [1,1,.4,.4,1,1])
    gain = max(0.,h[2]/10-h[0])+max(0.,h[3]/10-h[5])
    check(abs(baseline+gain+y.fun)<1e-9,'coverage discrepancy')
    return {'symmetric_coverage':baseline,'optimal_coverage':float(baseline+gain),
            'optimal_minus_symmetric':float(gain), 'joint_lp_coverage':float(-y.fun)}


def run(path):
    system = lp_system()
    rng = np.random.default_rng(194810)
    improvements = 0
    for h in rng.dirichlet(np.ones(6),size=200):
        improvements += int(optimum(h,system)['optimal_minus_symmetric']>0)
    check(improvements>0, 'expected a distribution with strict gain')
    for left,right in product((F(0),F(1)),repeat=2):
        s = [left,F(1),F(1,2)-left/10,F(1,2)-right/10,F(1),right]
        c,b = verify(s)
        check(all(0<=x<=p and 0<=y<=p for x,y,p in zip(c,b,s)), 'infeasible optimum')
    source = path.read_bytes()
    reddit = {}
    for key,case in json.loads(source)['cohorts'].items():
        h = np.array(case['posthoc_signed_coverage_check']['signed_source_mass'])
        stats = optimum(h,system)
        check(abs(case['metrics']['symmetric_coverage']['estimate']-stats['symmetric_coverage'])<1e-12,
              'reference coverage mismatch')
        reddit[key] = stats
    check(len(reddit)==4, 'expected four signed histograms')
    return {'scope':'Exact exchangeable laws and a numerical coverage check for two targets. '
                    'Reddit histograms are retrospective and use repeated pairs and workers.',
            'exact_verification':exact_cases(), 'guided_parity_example':parity(),
            'coverage_lp':{'random_histograms':200,'strict_improvements':improvements,
                           'tolerance':1e-9,'feasible_analytic_corner_rules_checked':4},
            'guided_release_sha256':sha256(source).hexdigest(),'reddit':reddit}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--guided',type=Path,default=ROOT/'results'/'guided_release.json')
    p.add_argument('--out',type=Path,default=ROOT/'results'/'joint_audit.json')
    args=p.parse_args()
    result=run(args.guided)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Joint audit verified for',len(result['reddit']),'observed histograms.')

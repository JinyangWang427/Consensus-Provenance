"""Exact checks of simultaneous identification for several future ballots.

Only Python's standard library is needed. The polynomial constraints are
computed from the full distribution of the future count. No fitted parameters
or samples from a human archive enter this verification.
"""
import argparse
from fractions import Fraction as Q
import json
from math import comb
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1]/'results'/'panel_depth.json'


def require(test, reason):
    if not test:
        raise ArithmeticError(reason)


def coeff(a, b, k):
    """Coefficient of p^k in p^a(1-p)^b."""
    return (-1)**(k-a)*comb(b,k-a) if a <= k <= a+b else 0


def rank(rows):
    """Row echelon reduction over the rationals."""
    pivots = {}
    for row in rows:
        x = list(map(Q,row))
        for i in sorted(pivots):
            if x[i]:
                x = [u-x[i]*v for u,v in zip(x,pivots[i])]
        if any(x):
            i = next(k for k,v in enumerate(x) if v)
            pivots[i] = [v/x[i] for v in x]
    return len(pivots)


def constraints(n, d):
    # Compute restrictions for the mass of h future dissenters, all h.
    # Its monomial coefficients of orders n+1,...,n+d must vanish.
    m = n//2
    count = [[comb(n,j)*comb(d,h)*(
                coeff(n-j+d-h, j+h, k) + coeff(j+h, n-j+d-h, k))
              for j in range(m+1)]
             for k in range(n+1,n+d+1) for h in range(d+1)]
    # Independently form the directed majority polynomial A.
    degree = [[comb(n,j)*coeff(n-j,j,k) for j in range(m+1)]
              for k in range(n-d+1,n+1)]
    require(rank(count)==rank(degree)==rank(count+degree)==d,(n,d,'row spaces'))
    return count


def hidden_joint(n, d):
    """For each source margin j, compute P(release, h hidden dissenters | j)."""
    m = n//2
    return [[Q(comb(j,h)*comb(n-j,d-h),comb(n,d)) if j-h<=m-d else Q(0)
             for h in range(d+1)] for j in range(m+1)]


def exchangeable(n, d, joint):
    # Every binary exchangeable law is a mixture over these fixed totals.
    for total in range(n+d+1):
        left, right = [Q(0)]*(d+1), [Q(0)]*(d+1)
        for k in range(max(0,total-d), min(total,n)+1):
            prob = Q(comb(n,k)*comb(d,total-k),comb(n+d,total))
            row = joint[min(k,n-k)]
            for h, value in enumerate(row):
                left[h] += prob*value
            dissent = d-total+k if k>n//2 else total-k
            right[dissent] += prob*sum(row)
        require(left==right,(n,d,total,'future count'))
    return n+d+1


def gradients():
    # n=5, two independent future ballots. Work with unnormalized risk.
    tested = 0
    for i in range(21):
        p = Q(i,20)
        for u in (Q(1,7), Q(1,2), Q(4,5)):
            w = Q(7,3)
            for d in (1,2):
                joint = hidden_joint(5,d)
                mismatch = noise = noise_hat = error_hat = alignment = alignment_hat = Q(0)
                for k in range(6):
                    mass = comb(5,k)*p**k*(1-p)**(5-k)
                    j = min(k,5-k)
                    winner = int(k>2)
                    keep = sum(joint[j])
                    actual = u-winner
                    mean = u-p
                    mismatch += mass*keep*w*(actual-mean)**2
                    noise += mass*keep*w*p*(1-p)
                    alignment += mass*keep*w*actual*mean
                    for h, ph in enumerate(joint[j]):
                        # A random hidden ballot chooses B with probability b.
                        b = Q(d-h,d) if winner else Q(h,d)
                        alignment_hat += mass*ph*w*actual*(u-b)
                        noise_hat += mass*ph*w*(h==1)/2
                        error_hat += mass*ph*w*(h==2)
                require(alignment==alignment_hat,(p,u,d,'alignment'))
                if d==2:
                    require((noise,mismatch)==(noise_hat,error_hat),(p,u,d,'MSE'))
                tested += 1
    return tested


def ambiguity():
    # At a given z=p(1-p), T_r=p^r+(1-p)^r is an exact rational polynomial.
    # Evaluate at two mixtures that agree through order two in z.
    def atom(z):
        powers = [Q(2),Q(1)]
        for _ in range(2,8):
            powers.append(powers[-1]-z*powers[-2])
        hist = [comb(5,j)*z**j*powers[5-2*j] for j in range(3)]
        accept = [Q(1),Q(1),Q(2,5)]
        # Each component integrates source count and two future ballots directly.
        joint = [sum(accept[j]*comb(5,j)*comb(2,h)*z**min(j+h,7-j-h)
                     *powers[abs(7-2*(j+h))] for j in range(3)) for h in range(3)]
        return hist+joint

    def mix(weights):
        x = [sum(w*v for w,v in zip(weights,col)) for col in
             zip(*(atom(t) for t in [Q(0),Q(1,16),Q(3,16),Q(1,4)]))]
        D = sum(x[3:])
        return dict(source=x[:3],coverage=D,support=(x[3]+x[4]/2)/D,
                    future_dissent=[v/D for v in x[3:]])

    left = mix([Q(1,3),0,Q(2,3),0])
    right = mix([0,Q(2,3),0,Q(1,3)])
    for k in ('source','coverage','support'):
        require(left[k]==right[k],k)
    gap = abs(left['future_dissent'][2]-right['future_dissent'][2])
    require(gap==Q(3,440),'ambiguity of two dissenters')
    return dict(first=left,second=right,both_dissent_gap=gap)


def verify():
    sizes = []
    for n in range(3,18,2):
        m = n//2
        totals = 0
        for d in range(1,m+1):
            count = constraints(n,d)
            joint = hidden_joint(n,d)
            keep = list(map(sum,joint))
            require(all(0<u<=1 for u in keep),(n,d,'inclusion'))
            require(all(sum(x*y for x,y in zip(row,keep))==0 for row in count),
                    (n,d,'polynomial identity'))
            if d==1:
                require(keep==[Q(1)]*m+[Q(m,n)],(n,d,'one'))
            if d==m:
                require(keep==[Q(comb(m,j),comb(n,j)) for j in range(m+1)],(n,d,'maximal'))
                require(all(not x or j==h for j,r in enumerate(joint) for h,x in enumerate(r)),
                        (n,d,'histogram'))
            totals += exchangeable(n,d,joint)
        # One further ballot would force every inclusion probability to vanish.
        constraints(n,m+1)
        sizes.append(dict(source_votes=n,max_future=m,max_depth_inclusion=keep,
                          depth_rank_checks=m+1,exchangeable_cases=totals))
    return dict(arithmetic='exact rational',panels=sizes,
                polynomial_rowspace_checks=sum(v['depth_rank_checks'] for v in sizes),
                exchangeable_total_checks=sum(v['exchangeable_cases'] for v in sizes),
                gradient_configurations=gradients(),one_ballot_ambiguity=ambiguity())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUTPUT)
    p.add_argument('--check',action='store_true')
    a = p.parse_args()
    result = json.dumps(verify(),default=str,indent=2)+'\n'
    if a.check:
        require(result==a.out.read_text(),'certificate differs')
    else:
        a.out.write_text(result)
    print('Panel depth and gradient checks passed.')

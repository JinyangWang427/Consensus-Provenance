"""Verify a hard-budget minimax sandwich using only standard-library integers.

Run python3 -B theory/flip_certificate.py
Input is a small list of integer prior weights. No optimization or external
labels are used for verification. All bounds are Fractions until display.
"""
import argparse
from functools import lru_cache
from fractions import Fraction
import json
from math import comb, lcm, sqrt
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
N=32
R=3*N
PRECISION=10**10
UNIT=10**10
TARGET=Fraction(1,40)**2


def require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def verify_family():
    """Enumerate all labelled seven-vote strings at p=0 and 1. Mix linearly."""
    from itertools import combinations
    for p in (0,1):
        masses=[1-p,5*p,9*(1-p),5*p]
        joint=[[Fraction(0) for _ in range(4)] for _ in range(3)]
        for i,m in enumerate(masses):
            for slots in combinations(range(7),i):
                a=sum(k<5 for k in slots)
                j=min(a,5-a)
                x,y=(int((k in slots)!=(a>=3)) for k in (5,6))
                joint[j][2*x+y]+=Fraction(m,10*comb(7,i))
        q=list(map(sum,joint))
        require(q==[Fraction(x,7) for x in (1,3,3)],'histogram')
        conditional=[[v/q[j] for v in row] for j,row in enumerate(joint)]
        require(conditional[2]==[1-p]+[Fraction(p,3)]*3,'close endpoint')
        # The synthetic first vote is a thinned complement. For each value
        # of p=E, the second can be drawn from the actual endpoint row.
        t=Fraction(2*p,3)
        for j,prob in [(2,t),(1,(1-t)/2),(0,Fraction(3,5)*(1-(1-t)/2))]:
            require(sum(conditional[j][2:])==prob,'channel')
            require(sum(conditional[j])==1 and min(conditional[j])>=0,'joint')


def posterior(prior):
    """Unnormalized likelihood at each prior node. beta=k/96, p=k/32."""
    require(len(prior)==N+1 and all(type(w)==int and w>0 for w in prior),'prior')
    @lru_cache(None)
    def moments(a,d,f):
        vals=[w*k**a*(R-3*k)**d*(R-2*k)**f for k,w in enumerate(prior)]
        return sum(vals),sum(k*z for k,z in enumerate(vals)),sum(k*k*z for k,z in enumerate(vals))
    return moments


def leaf_loss(W,T,V,scale):
    # Round DOWN only, with all continuation values on the same scale.
    return ((W*V-T*T)*scale)//W


def adaptive_lower(B,prior):
    moments=posterior(prior)
    @lru_cache(None)
    def value(b,a,d,f):
        if b==0:
            return leaf_loss(*moments(a,d,f),UNIT*R**(B-a-d-f))
        fresh=2*value(b-1,a+1,d,f)+value(b-1,a,d,f+1)
        if f==0:
            return fresh
        follow=value(b-1,a+1,d,f-1)+value(b-1,a,d+1,f-1)
        return min(fresh,follow)
    ans=Fraction(value(B,0,0,0),sum(prior)*R**(B+2)*UNIT)
    states=value.cache_info().currsize
    value.cache_clear()
    return ans,states


def single_lower(B,prior):
    total=0
    for a in range(B+1):
        z=[w*(2*k)**a*(R-2*k)**(B-a) for k,w in enumerate(prior)]
        W,T,V=sum(z),sum(k*y for k,y in enumerate(z)),sum(k*k*y for k,y in enumerate(z))
        total+=comb(B,a)*leaf_loss(W,T,V,UNIT)
    return Fraction(total,sum(prior)*R**(B+2)*UNIT)


def fixed_lower(B,prior):
    # Given two ballots, E ~ Bernoulli(p) dominates every complete pair.
    # Every single is a garbling of a 3-2 first response. At a common prior,
    # minimize over ALL allocations. A randomized mixture cannot improve this.
    moments=posterior(prior)
    losses=[]
    for n in range(B//2+1):
        m=B-2*n
        total=0
        for i in range(n+1):
            for j in range(m+1):
                ways=comb(n,i)*comb(m,j)*3**i*2**j
                total+=ways*leaf_loss(*moments(i+j,n-i,m-j),UNIT)
        losses.append(Fraction(total,sum(prior)*R**(n+m+2)*UNIT))
    return min(losses),losses.index(min(losses))


def round_p(m):
    """Round the posterior mean of p to a deployable rational."""
    w,t,_=m
    return (2*t*PRECISION+N*w)//(2*N*w)


def policies(B,kind,prior):
    moments=posterior(prior)
    if kind=='fixed':
        # One fixed witness suffices for the upper bound.
        n,m=divmod(B,2)
        for i in range(n+1):
            for j in range(m+1):
                a,d,f=i+j,n-i,m-j
                yield a,d,f,comb(n,i)*3**i*2**j,round_p(moments(a,d,f))
    elif kind=='single':
        for a in range(B+1):
            # Likelihood (2p/3)^a (1-2p/3)^(B-a).
            yield (a,0,B-a,comb(B,a)*2**a,round_p(moments(a,0,B-a)))
    else:
        # y counts immediate objections, k objections following support,
        # d complete endorsements and f a final, unpaired endorsement.
        for f in (0,1):
            for k in range((B-f)//2+1):
                for d in range((B-f)//2-k+1):
                    y=B-2*k-2*d-f
                    paths=comb(y+k+d,d)*comb(y+k,k)
                    yield (y+k,d,f,paths*2**y,round_p(moments(y+k,d,f)))


def polynomial(B,kind,prior,enumerate_states=policies):
    """Bernstein coefficients of beta MSE under the given deterministic policy."""
    deg=B+2
    sums=[0]*(deg+1)
    mass=[0]*(B+1)
    for a,d,f,paths,x in enumerate_states(B,kind,prior):
        # likelihood = paths * p^a/3^a * (1-p)^d * ((1-p)+p/3)^f.
        # Elevate to degree B with (p+1-p)^h, denominator 3^B.
        h=B-a-d-f
        for i in range(f+1):
            c=paths*comb(f,i)*3**(B-a-i)
            for j in range(h+1):
                w=c*comb(h,j)
                pos=a+i+j
                mass[pos]+=w
                # (x - PRECISION*p)^2 = (x*(1-p)+(x-PRECISION)*p)^2
                sums[pos]+=w*x*x
                sums[pos+1]+=2*w*x*(x-PRECISION)
                sums[pos+2]+=w*(x-PRECISION)**2
    require(all(c==3**B*comb(B,j) for j,c in enumerate(mass)),'terminal probabilities')
    common=lcm(*(comb(deg,i) for i in range(deg+1)))
    coeff=[sums[i]*(common//comb(deg,i)) for i in range(deg+1)]
    return coeff,common*3**B*9*PRECISION**2


def upper(B,kind,prior,depth=6,enumerate_states=policies):
    """Subdivide rational Bernstein polynomials at dyadic midpoints."""
    coeff,scale=polynomial(B,kind,prior,enumerate_states)
    n=len(coeff)-1
    def recur(v,k):
        if not k:
            return max(v)
        left,right=[],[]
        for i in range(n+1):
            left.append(v[0]<<(n-i))
            right.append(v[-1]<<(n-i))
            v=[x+y for x,y in zip(v,v[1:])]
        return max(recur(left,k-1),recur(right[::-1],k-1))
    return Fraction(recur(coeff,depth),scale<<(n*depth))


def deploy(budget,prior,read_first,kind='follow'):
    """Read a first objection and possibly request a second via a callback."""
    if kind not in ('single','follow','fixed') or budget<1:
        raise ValueError('Invalid policy or budget')
    a=d=f=0
    if kind=='fixed':
        for _ in range(budget//2):
            first,second=read_first()
            # Charge both regardless of the first response.
            event=max(first,second())
            a+=int(event)
            d+=1-int(event)
        if budget%2:
            first,_=read_first()
            a+=int(first)
            f+=1-int(first)
        return Fraction(round_p(posterior(prior)(a,d,f)),3*PRECISION)
    for _ in range(budget):
        if kind=='follow' and f:
            f-=1
            if second():
                a+=1
            else:
                d+=1
        else:
            first,second=read_first()
            if first:
                a+=1
            else:
                f+=1
    ratio=round_p(posterior(prior)(a,d,f))
    return Fraction(ratio,3*PRECISION)


def verify(path):
    verify_family()
    priors= json.loads(path.read_text())['priors']
    rows={}
    for name,kind,b in [('adaptive53','follow',53),('adaptive54','follow',54),
                        ('single77','single',77),('single78','single',78),
                        ('adaptive64','follow',64)]:
        prior=priors[name]
        lo,states=(adaptive_lower(b,prior) if kind=='follow' else (single_lower(b,prior),b+1))
        hi=upper(b,kind,prior)
        require(0<lo<=hi,name)
        if b in [53,77]:
            require(lo>TARGET,name+' lower threshold')
        else:
            require(hi<=TARGET,name+' upper threshold')
        if b==64:
            require(hi*1000**2 < lo*1007**2,'relative RMSE within 0.7 percent')
        rows[name]=dict(budget=b,states=states,lower=str(lo),upper=str(hi),
                        lower_rmse_pp=100*sqrt(lo),upper_rmse_pp=100*sqrt(hi))
        print(name, '%.7f <= worst-case optimal RMSE (pp) <= %.7f' %
              (100*sqrt(lo),100*sqrt(hi)),states,flush=True)
    # Pair-only optimum is 1/[36*(sqrt(n)+1)^2]. At target 1/40 RMSE
    # compare n to (40/6-1)^2 = 289/9 without floating point.
    require(32*9<289<=33*9,'pairs budget')
    for b in (64,65):
        key='fixed'+str(b)
        lo,n=fixed_lower(b,priors[key])
        hi=upper(b,'fixed',priors[key])
        require(0<lo<=hi,key)
        require(lo>TARGET if b==64 else hi<=TARGET,key+' threshold')
        rows[key]=dict(budget=b,prior_best_pair_count=n,lower=str(lo),upper=str(hi),
                       lower_rmse_pp=100*sqrt(lo),upper_rmse_pp=100*sqrt(hi))
        print(key,'%.7f <= optimal fixed RMSE (pp) <= %.7f'%(100*sqrt(lo),100*sqrt(hi)))
    print('Minimum extra ballots for worst-case RMSE <= 2.5 pp: adaptive 54, fixed mix 65, pairs 66, single 78.')
    return dict(target_mse=str(TARGET),minimum_budget=dict(adaptive=54,fixed_mix=65,complete_pairs=66,single=78),
                bounds=rows,scope='Population, binary, 7 exchangeable positions, known margins, '
                                  'independent 3-2 draws available, no covariates, at most two '
                                  'new labels per record. Conditional flip probability only. '
                                  'Proof covers all q with close panels by a common upper strategy '
                                  'and a least-favorable subfamily at q=(1,3,3)/7. Not empirical SOTA.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prior',type=Path,default=ROOT/'results/flip_design.json')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    result=verify(args.prior)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+'\n')

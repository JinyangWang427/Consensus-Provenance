"""Independent ordinary-power and translated interval check for the strict two-batch rule."""
from collections import Counter
from math import comb,lcm,sqrt
from fractions import Fraction as F
import json
from pathlib import Path

def poly(B,w,n,decision):
    D=10**10
    N=len(w)-1
    q=Counter()
    for y,k in enumerate(decision):
        z=n-y
        u=B-n-k
        assert min(k,z-k,u)>=0
        for h in range(k+1):
            for x in range(u+1):
                a,d,f=y+h+x,k-h,z-k+u-x
                q[a,d,f]+=comb(n,y)*comb(k,h)*comb(u,x)*2**(y+x)*3**(B-a-f)
    c=[0]*(B+3)
    mass=[0]*(B+1)
    for (a,d,f),v in q.items():
        L=[r*i**a*(N-i)**d*(3*N-2*i)**f for i,r in enumerate(w)]
        x=int(F(sum(i*t for i,t in enumerate(L)),N*sum(L))*D+F(1,2))
        for j in range(d+1):
            for b in range(f+1):
                i=a+j+b
                s=v*comb(d,j)*(-1)**j*comb(f,b)*(-2)**b*3**(f-b)
                mass[i]+=s
                c[i]+=s*x*x
                c[i+1]-=2*s*x*D
                c[i+2]+=s*D*D
    assert mass==[3**B]+[0]*B
    return c,3**B*9*D**2

def prove(terms,h=64):
    c,den=terms
    deg=len(c)-1
    common=lcm(*(comb(deg,k) for k in range(deg+1)))
    mx=0
    for i in range(h):
        a=[sum(c[j]*comb(j,k)*i**(j-k)*h**(deg-j) for j in range(k,deg+1))
           for k in range(deg+1)]
        b=[sum(a[k]*comb(j,k)*(common//comb(deg,k)) for k in range(j+1))
           for j in range(deg+1)]
        mx=max(mx,max(b))
    return F(mx,common*h**deg*den)


if __name__=='__main__':
    directory=Path(__file__).resolve().parents[1]/'results'
    refs=json.loads((directory/'flip_batches.json').read_text())
    for label in ('54','55','design'):
        info=json.loads((directory/('flip_batches_'+label+'.json')).read_text())
        B,n,w=info['budget'],info['opening'],info['prior']
        threshold=info.get('threshold',0)
        follow=[min(B-n,n-y) if y>=threshold else 0 for y in range(n+1)]
        hi=prove(poly(B,w,n,follow))
        if hi!=F(refs[str(B)]['upper_mse']) or hi>F(1,1600):
            raise ArithmeticError('independent polynomial disagrees')
        print('Ordinary-power check',B,n,100*sqrt(hi),'pp')

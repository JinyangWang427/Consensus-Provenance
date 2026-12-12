"""Uniform minimax two-vote forecast from three five-vote margin counts.

For s[0]>0, use q @ decoder(s) / (q @ s) for an unfiltered histogram q,
then project the resulting vector onto the simplex if it has negative entries.
The formula is linear in the histogram before normalizing by coverage.
"""
import numpy as np


def decoder(s):
    x,y,w = s = np.asarray(s,dtype=float)
    if x<=0 or min(s)<0 or max(s)>1:
        raise ValueError("Need valid inclusion probabilities with s[0] positive")
    B=5*x-15*y+10*w
    f=(x+5*y+10*w)/16
    h=np.sqrt(x)+np.sqrt(f)
    k=np.sqrt(h*h-B/16)
    C=1/(128*(h+k)**2)
    u=np.sqrt(x)/h
    v=k/(h+k)
    a=.25*(u+(1-u)*v)
    c=.25*u*(1-v)
    # P + C D = z(z-a)^2, P - C D = (z-1/4)(z-c)^2.
    assert np.allclose([c*c/4,a*a-c*c-c/2,.25+2*c-2*a],
                       2*C*np.array([x,5*(y-x),B]),atol=1.e-14,rtol=1.e-12)
    m1=np.array([0,.2,.3])
    m2=np.array([0,0,.1])
    m3=2*a*m2-a*a*m1+C*s
    A=x+(-6*x+5*y)*m1+(9*x-20*y+10*w)*m2+(-2*x+10*y-20*w)*m3
    Z=x*m1+5*(y-x)*m2+B*m3
    return np.column_stack([A-Z,2*Z,s-A-Z])


if __name__=="__main__":
    from math import comb
    p=np.linspace(0,1,10001)
    ks=np.arange(6)
    hist=np.array([comb(5,j)*p**j*(1-p)**(5-j) for j in ks]).T
    q=hist[:,:3]+hist[:,::-1][:,:3]
    oppose=np.where(ks[None,:]<3,p[:,None],1-p[:,None])
    future=np.stack([(1-oppose)**2,2*oppose*(1-oppose),oppose**2],axis=-1)
    settings=np.vstack([np.random.default_rng(32512).uniform(.001,1,(100,3)),
                        [1,.4,.1],[1,1,.4],[1,1,1],[1,1,.6],[1,0,0]])
    for s in settings:
        x,y,w=s
        A=-2*x+10*y-20*w
        B=5*x-15*y+10*w
        t=max(abs(A)+abs(B),2*abs(B))
        h=np.sqrt(x)+np.sqrt((x+5*y+10*w)/16)
        bound=t/(128*(h+np.sqrt(h*h-B/16))**2)
        actual=((hist*s[np.minimum(ks,5-ks)])[:,:,None]*future).sum(1)
        tv=.5*np.abs(q@decoder(s)-actual).sum(1)/(q@s)
        np.testing.assert_allclose(tv.max(),bound,atol=2.e-13)
    np.testing.assert_allclose(decoder([1,.4,.1]),np.diag([1,.4,.1]),atol=1.e-14)
    r=509/512-np.array([0,37/320,463/640])
    z=np.array([0,.2,.3])
    np.testing.assert_allclose(decoder([1,1,1]),np.column_stack([r-z,2*z,1-r-z]))
    print("Checked uniform raw TV bound at 10,001 probabilities for each of",len(settings),"policies.")

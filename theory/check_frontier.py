"""Check the five-vote coverage versus two-voter identification frontier.

Use rational arithmetic for 128 ballot strings, all vertices of the joint
budget polytope and conditional LPs. Separately check the uniform formula
at numerical maximizers and on a grid of moment pairs.
"""
import argparse
from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import comb, sqrt
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[1]/'results'/'frontier.json'
B = Q(1,4)
FULL = (Q(1),Q(1),Q(1))
ONE = (Q(1),Q(1),Q(2,5))
TWO = (Q(1),Q(2,5),Q(1,10))


def require(test, what):
    if not test:
        raise ArithmeticError(what)


def dot(x, y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def solve(equations):
    """Return None if the active normals are linearly dependent."""
    a = [list(map(Q,row))+[Q(rhs)] for row,rhs in equations]
    for j in range(len(a)):
        pivot = next((i for i in range(j,len(a)) if a[i][j]),None)
        if pivot is None:
            return None
        a[j],a[pivot] = a[pivot],a[j]
        a[j] = [v/a[j][j] for v in a[j]]
        for i,row in enumerate(a):
            if i!=j and row[j]:
                a[i] = [v-row[j]*w for v,w in zip(row,a[j])]
    return tuple(row[-1] for row in a)


def vertices(constraints):
    n = len(constraints[0][0])
    result = set()
    for active in combinations(constraints,n):
        x = solve(active)
        if x is not None and all(dot(row,x)<=rhs for row,rhs in constraints):
            result.add(x)
    require(result,'empty polytope')
    return result


def coefficients():
    """Compute P(J=j,H=h | p) in the z=p(1-p) basis without the slope formula."""
    # Each of the three source margins has a row per future dissent count.
    poly = [[[0]*8 for _ in range(3)] for _ in range(3)]
    for bits in product((0,1),repeat=7):
        k = sum(bits[:5])
        j = min(k,5-k)
        h = sum(y!=(k>=3) for y in bits[5:])
        ones = sum(bits)
        # Expand p**ones * (1-p)**(7-ones) as a power series.
        for r in range(8-ones):
            poly[h][j][ones+r] += (-1)**r*comb(7-ones,r)
    # The smallest p power in z**r is p**r, with coefficient one.
    result = []
    for rows in poly:
        values = []
        for row in rows:
            coeff=[]
            for r in range(4):
                c = row[r]
                coeff.append(c)
                for j in range(r+1):
                    row[r+j] -= c*(-1)**j*comb(r,j)
            require(not any(row),'not cubic in z')
            values.append(coeff)
        result.append(values)
    return result


def frontier(t):
    t = Q(t)
    if not 0<=t<=12:
        raise ValueError(t)
    if t<=8:
        return Q(1),Q(2,5)+3*t/40,Q(1,10)+t/16
    return Q(1),Q(1),t/10-Q(1,5)


def box(n):
    return [(tuple(sign*int(i==j) for i in range(n)),int(sign>0))
            for j in range(3) for sign in (-1,1)]


def joint(slopes):
    # Polytopes in (x,y,w,T). The six slope inequalities bound total
    # variation since the three coordinates sum to zero.
    constraints = box(4)+[((0,0,0,-1),0),((0,0,0,1),12)]
    for row in slopes:
        for sign in (-1,1):
            constraints.append((tuple(sign*c for c in row)+(-1,),0))
    corners=vertices(constraints)
    for x,y,w,t in corners:
        require(x<=1 and y<=1 and y<=Q(2,5)+3*t/40,'wide bins')
        require(y+2*w<=Q(3,5)+t/5,'joint bound')
    # These are affine inequalities, so checking the vertices suffices.
    # The two piecewise affine segments stay feasible by convexity.
    for t in (0,8,12):
        x,y,w=frontier(t)
        require(all(dot(row,(x,y,w,t))<=b for row,b in constraints),'frontier feasibility')
        require(y==min(Q(1),Q(2,5)+Q(3*t,40)) and y+2*w==Q(3,5)+Q(t,5),'attainment')
    require(frontier(0)==TWO and frontier(12)==FULL,'end policies')
    # For z in [0,1/4], q1-q2/2=5 E[z(1-4z)] >= 0. Thus all three terms
    # x, y and y+2w have nonnegative coefficients in coverage. T>12 is
    # dominated by full release, though some other rules have cost above 12.
    return {'joint_constraints':len(constraints),'joint_vertices':len(corners),
            'budget_knots':{str(t):list(map(str,frontier(t))) for t in (0,8,12)},
            'attainment':'All three coordinate bounds met on both affine segments.'}


def moments(law):
    require(all(0<=z<=B and v>=0 for z,v in law) and sum(v for _,v in law)==1,'invalid law')
    return tuple(sum(v*z**r for z,v in law) for r in range(4))


def extremal(u,v):
    """u and v parameterize every admissible mean and variance on [0,1/4]."""
    m1 = B*u
    m2 = B**2*(u**2+u*(1-u)*v)
    if u in (0,1):
        return (moments([(m1,Q(1))]),)*2
    low=m2/m1
    high=(B*m1-m2)/(B-m1)
    left=moments([(Q(0),1-m1/low),(low,m1/low)])
    right=moments([(high,(B-m1)/(B-high)),(B,(m1-high)/(B-high))])
    require(left[:3]==right[:3]==(1,m1,m2),'same histogram')
    require(left[3]==m2**2/m1 and right[3]==B*m2-(B*m1-m2)**2/(B-m1),'extrema')
    require(right[3]-left[3]==B**3*u*(1-u)*v*(1-v),'moment width')
    return left,right


def law_from_moments(poly,m):
    values=tuple(tuple(dot(c,m) for c in row) for row in poly)
    require(min(min(row) for row in values)>=0 and sum(map(sum,values))==1,'mass')
    return values


def radius(endpoints, q, s):
    d = dot(q,s)
    left,right = [[dot(row,s)/d for row in table] for table in endpoints]
    require(sum(left)==sum(right)==1,'conditional masses')
    # Half the endpoint TV distance. Their midpoint is itself a feasible law.
    return sum(abs(l-r) for l,r in zip(left,right))/4


def conditional_lp(endpoints, q, bound):
    # At fixed q, all TV errors on this segment are constrained by requiring
    # half the distance between its endpoints to be <= bound. Use the L1
    # epigraph (all eight sign choices), independent of the simplified t.
    left,right=endpoints
    diff=[[r-l for r,l in zip(a,b)] for a,b in zip(right,left)]
    constraints=box(3)
    for signs in product((-1,1),repeat=3):
        row=tuple(dot(signs,c)-4*bound*p for c,p in zip(zip(*diff),q))
        constraints.append((row,0))
    return max(dot(q,s) for s in vertices(constraints))


def conditional(poly):
    tested=degenerate=cases=0
    sample={}
    grid=[Q(i,4) for i in range(5)]
    for u,v in product(grid,repeat=2):
        if u in (0,1) and v:
            continue
        lo,hi=extremal(u,v)
        endpoints=[law_from_moments(poly,m) for m in (lo,hi)]
        q=tuple(map(sum,zip(*endpoints[0])))
        require(q==tuple(map(sum,zip(*endpoints[1]))) and 2*q[1]>=q[2],'source law')
        require(q[0]==1-5*lo[1]+5*lo[2] and q[1]==5*lo[1]-15*lo[2]
                and q[2]==10*lo[2],'margin polynomials')
        width=hi[3]-lo[3]
        require(radius(endpoints,q,ONE)*dot(q,ONE)==radius(endpoints,q,FULL)==6*width,
                'one-vote versus full ambiguity')
        if u==v==Q(1,2):
            sample={'m1':str(lo[1]),'m2':str(lo[2]),'m3_range':[str(lo[3]),str(hi[3])],
                    'histogram':list(map(str,q)),
                    'policies':{name:{'coverage':str(dot(q,s)),'tv_radius':str(radius(endpoints,q,s))}
                                for name,s in [('two',TWO),('one',ONE),('full',FULL),('knot_8',frontier(8))]}}
        tested+=1
        if not width:
            degenerate+=1
            require(conditional_lp(endpoints,q,0)==1,'full retention at zero width')
            cases+=1
            continue
        last=None
        for t in [0,1,Q(7,2),7,8,9,Q(23,2),12]:
            s=frontier(t)
            d=dot(q,s)
            bound=width*t/(2*d)
            require(radius(endpoints,q,s)==bound,'conditional radius')
            require(last is None or bound>last,'strict monotonicity')
            last=bound
            require(conditional_lp(endpoints,q,bound)==d,'conditional optimum')
            cases+=1
    return {'histograms':tested,'zero_width_histograms':degenerate,
            'conditional_rational_LPs':cases,'example':sample}


def uniform(poly):
    """Numerical check of the uniform TV radius for positive x.

    At given normalized moments (u,v), evaluate coverage directly from the
    source-bin probabilities. At the predicted maximizer also construct the
    two extremal populations and evaluate their actual distance.
    """
    b=float(B)
    settings={f'T={i/2:g}':frontier(Q(i,2)) for i in range(25)}
    settings.update({'one_ballot':ONE,'partial_unanimity':(Q(1,2),Q(1),Q(2,5))})
    values={}
    for name,s in settings.items():
        x,y,w=map(float,s)
        t=max(abs(float(dot([row[-1] for row in table],s))) for table in poly)
        coefficient=5*x-15*y+10*w
        d_fair=(x+5*y+10*w)/16
        ell=sqrt(x)+sqrt(d_fair)
        predicted=t*b**3/(2*(ell+sqrt(ell**2-b*b*coefficient))**2)

        def width_and_d(u,v):
            m1=b*u
            m2=b*b*(u*u+v*u*(1-u))
            width=b*m2-(b*m1-m2)**2/(b-m1)-m2**2/m1
            d=x*(1-5*m1+5*m2)+y*(5*m1-15*m2)+w*10*m2
            return width,d

        u=sqrt(x)/ell
        d0,d1=[width_and_d(u,v)[1] for v in (0,1)]
        v=sqrt(d0)/(sqrt(d0)+sqrt(d1))
        # Treat the floating candidate coordinates as rationals for the
        # independent evaluation of extremal laws from the ballot polynomials.
        laws=[law_from_moments(poly,m) for m in extremal(Q(u),Q(v))]
        q=tuple(map(sum,zip(*laws[0])))
        witness=float(radius(laws,q,s))
        require(abs(predicted-witness)<1e-13,'uniform witness')
        for i,j in product(range(1,100),repeat=2):
            width,d=width_and_d(i/100,j/100)
            require(t*width/(2*d)<=predicted+1e-13,'uniform grid')
        values[name]={'radius':predicted,'u':u,'v':v,'witness_radius':witness}
    require(all(values[f'T={i/2:g}']['radius']<values[f'T={(i+1)/2:g}']['radius']
                for i in range(24)),'uniform monotonicity grid')
    return {'policies':len(settings),'moment_pairs_per_policy':99**2,
            'witness_tolerance':1e-13,'examples':{k:values[k] for k in
                    ('T=0','T=8','T=12','one_ballot','partial_unanimity')}}


def run():
    poly=coefficients()
    slopes=[tuple(row[-1] for row in entries) for entries in poly]
    a=(-2,10,-20)
    b=(5,-15,10)
    require(slopes==[tuple(i-j for i,j in zip(a,b)),tuple(2*j for j in b),
                     tuple(-i-j for i,j in zip(a,b))],'cubic slopes')
    return {'scope':'Five conditionally iid source votes, two new votes, known population histogram. '
                    'All checks outside the uniform section use exact fractions. '
                    'The radius excludes sampling and worker shift.',
            'enumerated_ballot_strings':128,'cubic_rows_by_number_opposed':slopes,
            **joint(slopes),**conditional(poly),'uniform':uniform(poly)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUTPUT)
    args=parser.parse_args()
    values=run()
    args.out.write_text(json.dumps(values,indent=2)+'\n')
    print('Verified',values['joint_vertices'],'joint vertices and',
          values['conditional_rational_LPs'],'conditional LPs.')

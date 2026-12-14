"""Estimate the aggregate score of a K-draw plurality using a random reading order.

The policy accepts a callback rather than the pool. The full-panel calculation
is made only after all K draws have been paid for. Votes are integer equality
classes, -1 for nonanswers. A grade is binary. No grade drives a stop.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from operator import index


@lru_cache(None)
def trigger(rule, a, b):
    if rule == 'f2r':
        return a >= 2
    if rule.startswith('repeat') and rule[6:].isdigit():
        m=int(rule[6:])
        if m<2:
            raise ValueError('at least two repetitions required')
        return a>=m
    if rule.startswith('veto'):
        d=int(rule[4:])
        if d < 2:
            raise ValueError('veto margin must be at least two')
        return a-b>=d and b<d
    if not (rule.startswith('asc') and len(rule)==5 and rule[3:].isdigit()
            and 80<=int(rule[3:])<=99):
        raise ValueError(rule)
    # Exact integer version of upstream Adaptive-Consistency's Beta tail.
    n = a + b + 1
    return (100*sum(comb(n,i) for i in range(b+1))
            <= (100-int(rule[3:]))*(1 << n))


@lru_cache(maxsize=250000)
def words(rule, h):
    """Integer counts per distinct ordering of a multiset of valid class labels.

    Adapted from the last-letter recursion of exp_idea4_gp_condorcet
    src/vote_expectation.py. Collapse all marked letters into a single pass.
    Also count first hits on the last valid letter, to distinguish the Kth
    slot (not early) from a last valid letter followed by abstentions.
    """
    if not h:
        return 1, 1, 0, {}, {}
    multiplicity = Counter(h)
    total = live = 0
    hit = dict.fromkeys(multiplicity, 0)
    read = dict.fromkeys(multiplicity, 0)
    for x,t in multiplicity.items():
        j = h.index(x)+t
        child = h[:j-1] + ((x-1,) if x>1 else ()) + h[j:]
        w, alive, _, wins, seen = words(rule,child)
        total += t*w
        live += t*alive
        for v in multiplicity:
            # Track one designated letter of final count v. Deleting that
            # letter contributes once, deleting any other x contributes t or t-1.
            hit[v] += (t-(v==x))*wins.get(v,0)
            read[v] += (t-(v==x))*seen.get(v,0)
        hit[x] += wins.get(x-1,0)
        read[x] += seen.get(x-1,0)+alive
    last = 0
    a, b = h[0], h[1] if len(h)>1 else 0
    if a>b and trigger(rule,a,b):
        last = live
        hit[a] += live
        live = 0
    if live+sum(hit[x] for x in h)!=total:
        raise ArithmeticError('lost word')
    return total, live, last, hit, read


def tail(K,c,n,t):
    return F(sum(comb(c,j)*comb(K-c,n-j) for j in range(t,n+1)),comb(K,n))


@lru_cache(maxsize=75000)
def profile(rule, K, h):
    """Return early-hit probability per class and inclusion probability per slot."""
    n = sum(h)
    if rule == 'four':
        if K<7:
            raise ValueError('four-in-six requires K >= 7')
        win = {x:tail(K,x,6,4) for x in set(h)}
        charged = {}
        # Given the marked slot's position, the preceding slots are a
        # uniform sample from the other K-1. No two classes can reach four.
        for x in set(h) | ({0} if K>n else set()):
            def survival(t):
                k = min(t,6)
                removed = False
                s = F(1)
                for u in h:
                    take = u==x and not removed
                    removed |= take
                    s -= tail(K-1,u-take,k,4)
                return s
            charged[x] = (4+survival(4)+survival(5)+(K-6)*survival(6))/K
        return win,charged
    w,live,last,hits,seen = words(rule,h)
    win = {x:F(hits[x],w) for x in set(h)}
    if last:
        win[h[0]] -= F(last*n,w*K)
    charged = {x:F(seen[x],w*x) for x in set(h)}
    if K>n:
        # A null slot occupies any of the n+1 gaps. Read the final gap
        # exactly when there was no crossing on valid votes.
        charged[0] = F(sum(seen[x] for x in h)+live,w*(n+1))
    return win,charged


@dataclass(frozen=True)
class Panel:
    target: F
    early: F
    bias: F
    risk: F
    calls: F
    tokens: F
    full_tokens: int

    def complete(self,r):
        r = F(str(r))
        q = 1-(1-r)*self.early
        if not q:
            if self.bias:
                raise ValueError('no completion can absorb the early error')
            return self.target  # unreachable
        return self.target-(1-r)*self.bias/q


def count_index(value):
    """Require an integer index without rounding a fraction or parsing a string."""
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError('expected an integer count or vote ID') from exc


def slot(v, g, t):
    """Validate the observed fields and snapshot the slot as immutable Python ints."""
    v, t = count_index(v), count_index(t)
    # Binary float and NumPy boolean grades also occur in archived streams.
    if (v < -1 or t < 0 or getattr(g, 'ndim', 0) != 0 or g not in (0, 1)
            or (v == -1 and g)):
        raise ValueError('invalid slot')
    return v, int(g), t


def panel(groups, grades, costs, rule):
    K = len(groups)
    if not K or len(grades)!=K or len(costs)!=K:
        raise ValueError('invalid panel')
    counts, good, fee = Counter(), Counter(), Counter()
    for v,g,t in zip(groups,grades,costs):
        v,g,t = slot(v,g,t)
        if v>=0:
            counts[v]+=1
            good[v]+=int(g)
        fee[v]+=t
    h = tuple(sorted(counts.values(),reverse=True))
    win,charged = profile(rule,K,h)
    y = e = a = calls = tokens = F(0)
    for v,t in fee.items():
        x = counts[v]
        calls += charged[x]*(x or (K-sum(h)))
        tokens += charged[x]*t
        if not x:
            continue
        rate = F(good[v],x)
        if x==h[0]:
            y += rate/h.count(x)
        e += win[x]
        a += rate*win[x]
    b = a-y*e
    d = a*(1-y)**2+(e-a)*y**2
    if not (0<=a<=e<=1 and b*b<=d*e and 0<=tokens<=sum(fee.values()) and 1<=calls<=K):
        raise ArithmeticError('invalid profile')
    return Panel(y,e,b,d,calls,tokens,sum(fee.values()))


def run(K, rule, read, rng, audit=.1, *, method='pooled'):
    """Read a uniformly permuted stream. Returns (score, calls, tokens, early_hit).

    read() yields (vote, grade, completion_tokens). rng.random() must be
    independent of the order. A random audit flags one whole question.
    """
    if method not in ('pooled','ipw','independent','naive','raw','full'):
        raise ValueError(method)
    if not 0<=audit<=1 or (audit==0 and method in ('ipw','independent')):
        raise ValueError('invalid audit probability')
    K = count_index(K)
    if K<1 or (rule=='four' and K<7) or (rule=='f2r' and audit==0 and method=='pooled'):
        raise ValueError('unsupported K or uncorrectable design')
    if not audit and rule!='four' and not rule.startswith('veto') and method=='pooled':
        raise ValueError('positive audits required for generic rules')
    flagged = rng.random()<audit
    seen,first,rows = Counter(),{},[]
    z = None
    for t in range(1,K+1):
        v,g,c = row = slot(*read())
        rows.append(row)
        if t==K or z is not None or method=='full' or v<0:
            continue
        seen[v]+=1
        first.setdefault(v,int(g))
        top = seen.most_common(2)
        label,a = top[0]
        b = top[1][1] if len(top)>1 else 0
        hit = (t<=6 and a>=4) if rule=='four' else (a>b and trigger(rule,a,b))
        if hit:
            z = first[label]
            if method=='raw' or not flagged:
                return float(z), t, sum(x[2] for x in rows), True
    p = panel(*zip(*rows),rule)
    y = float(p.target)
    if method=='pooled':
        y = float(p.complete(audit))
    elif method=='independent' and flagged:
        y -= (1-audit)*float(p.bias)/audit
    elif method=='ipw' and z is not None:
        y = z+(y-z)/audit
    return y,K,p.full_tokens,z is not None

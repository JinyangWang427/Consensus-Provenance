"""One streaming evaluator backed by pinned upstream ASC and F2R source.

Use one Engine per Python process. No model answers are requested until read()
is called. Each read returns (class ID or -1, binary grade, completion length).
The stopping backend and the convention for scoring full ties are separate.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from . import check_upstream, screen, score


@dataclass(frozen=True)
class Observation:
    score: float
    raw: float
    calls: int
    tokens: int
    reason: str
    answer_class: int | None
    # First representative's grade of the library-selected answer. This is
    # well-defined for deterministic grading. See asc_native for author data.
    selected_grade: int | None


def full_score(rows):
    counts,good=Counter(),Counter()
    for v,g,_ in rows:
        if v!=-1:
            counts[v]+=1
            good[v]+=g
    if not counts:
        return 0.
    high=max(counts.values())
    winning=[v for v in counts if counts[v]==high]
    return float(Fraction(sum(good[v] for v in winning),high*len(winning)))


class Engine:
    """Delegate voting to the released modules, with one custom ASC criterion."""

    def __init__(self, data=check_upstream.ROOT/'data/maj', cache=None, offline=False):
        args=SimpleNamespace(data=Path(data),cache=Path(cache) if cache else None,offline=offline)
        asc,f2r=check_upstream.load_modules(args)
        self.asc=asc
        self.f2r=f2r
        always=asc.stop_criteria_dict['always_false']

        class MarginThree(always):
            def should_stop(self,answers,**kwargs):
                out=super().should_stop(answers,**kwargs)
                votes=f2r.Votes(answers)
                a,b=(sorted(votes.counts.values(),reverse=True)+[0])[:2]
                out['stop']=a-b>=3 and b<3
                return out

        self.fixed=asc.AC(max_gens=32,stop_criteria=always())
        self.margin=asc.AC(max_gens=32,stop_criteria=MarginThree())
        self.adaptive={'asc'+str(x):asc.AC(max_gens=32,
            stop_criteria=asc.BetaStoppingCriteria(conf_thresh=x/100))
            for x in check_upstream.LEVELS}
        self.repeat={'f2r':f2r.f2r,'m5':partial(f2r.m_repeat,m=5),
                     'esc2':partial(f2r.esc,w=2),'majority':f2r.majority}
        self.methods=('full',*self.adaptive,*self.repeat,'veto3','combined','truncated','zeros')

    def run(self, method, read):
        if method not in self.methods:
            raise ValueError(method)
        rows,valid,all_keys,first=[],[],[],{}
        cost=correct=0
        for n in range(1,33):
            v,g,t=read()
            if v < -1 or g not in (0,1) or t < 0 or (v==-1 and g):
                raise ValueError('bad generation record')
            v,g,t=int(v),int(g),int(t)
            rows.append((v,g,t))
            cost+=t
            correct+=g
            key=str(v) if v>=0 else None
            all_keys.append(key)
            if key is not None:
                valid.append(key)
                first.setdefault(key,g)
            if n==32:
                break
            winner=None
            if method in self.repeat and method!='majority':
                # A candidate is returned even when the budget runs out.
                # An unbilled sentinel reveals whether a real crossing occurred.
                candidate,used=self.repeat[method](all_keys+[None])
                if used<=n:
                    if used!=n or candidate is None:
                        raise ArithmeticError('inconsistent upstream exit')
                    winner=candidate
            elif key is not None and (method in self.adaptive or method=='veto3'
                                       or (method in ('combined','truncated') and n<=16)):
                rule=self.adaptive.get(method,self.margin)
                decision=rule.should_stop(valid,return_dict=True)
                if decision['stop']:
                    winner=decision['most_common']
            if winner is not None:
                value=first[winner]
                return Observation(float(value),float(value),n,cost,'vote',int(winner),value)
            if n==16 and method in ('zeros','combined') and not correct:
                return Observation(0.,0.,n,cost,'no_positive',None,None)
        if method in self.repeat:
            winner,used=self.repeat[method](all_keys)
            if used!=32:
                raise ArithmeticError('missed upstream crossing')
        elif valid:
            winner=self.fixed.should_stop(valid,return_dict=True)['most_common']
        else:
            winner=None
        raw=full_score(rows)
        if method in ('zeros','combined','truncated'):
            result=screen.design(*zip(*rows),16,method)
            value=float(result.complete(0))
        elif method=='veto3':
            value=float(score.panel(*zip(*rows),method).complete(0))
        else:
            value=raw
        return Observation(value,raw,32,cost,'complete',
                           int(winner) if winner is not None else None,
                           first[winner] if winner is not None else 0)

    def paired_asc(self, read, rng, *, threshold=95, audit=.1):
        """One upstream AC run, one observation bill, four alternative scores.

        The independent flag is assigned before the first draw, including on
        paths which naturally consume the whole budget. The original decision
        is retained in 'upstream'. Corrections only see completed panels.
        """
        method='asc'+str(threshold)
        if method not in self.adaptive or not 0<audit<=1:
            raise ValueError('unsupported ASC threshold or audit rate')
        flagged=bool(rng.random()<audit)
        rows=[]
        def consume():
            row=read()
            rows.append(row)
            return row
        original=self.run(method,consume)
        if flagged:
            while len(rows)<32:
                consume()
        scores=dict.fromkeys(('naive','ipw','independent','pooled'),original.raw)
        if len(rows)==32:
            p=score.panel(*zip(*rows),method)
            y=float(p.target)
            scores['naive']=y
            scores['ipw']=original.raw+(y-original.raw)/audit if original.calls<32 else y
            scores['independent']=y-((1-audit)*float(p.bias)/audit if flagged else 0.)
            scores['pooled']=float(p.complete(audit))
        return dict(upstream=original,flagged=flagged,calls=len(rows),
                    tokens=sum(int(t) for _,_,t in rows),scores=scores)

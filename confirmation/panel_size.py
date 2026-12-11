"""Paired exact finite-panel experiment with fixed release size and independent assessment."""
import argparse
import collections
import functools
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infinity import read_data

GRADES = (-2,-1,0,1,2)
NAMES = ["random3","closest3","all5","dissenter_present"]
COVAL_SHA = "e107b7d233baedbc8c1b9c3f9aef9739592b93f6f202b9e4503b9cd3ca00d759"


def split_hash(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)


def source_rows(coval, infinity):
    if hashlib.sha256(coval.read_bytes()).hexdigest()!=COVAL_SHA:
        raise ValueError("CoVal release digest mismatch")
    for line in coval.read_text().splitlines():
        row=json.loads(line)
        prompt=row["prompt_id"]
        ballots={}
        for a in row["metadata"]["assessments"]:
            personal=a["ranking_blocks"].get("personal")
            if not personal or len(personal)!=1:
                continue
            rank=personal[0].get("ranking","").replace(" ","")
            if not re.fullmatch(r"[ABCD]([>=][ABCD]){3}",rank) or set(rank)&set("ABCD")!=set("ABCD"):
                continue
            positions={z:k for k,tied in enumerate(rank.split(">")) for z in tied.split("=")}
            rat=a["annotator_id"]
            if rat in ballots and ballots[rat]!=positions:
                raise ValueError("Conflicting ratings by one participant")
            ballots[rat]=positions
        for first,second in itertools.combinations("ABCD",2):
            votes={rat:int(np.sign(pos[first]-pos[second])) for rat,pos in ballots.items()}
            strict=[v for v in votes.values() if v]
            if len(strict)>=6:
                yield "CoVal",prompt,strict,None
            # Stronger sensitivity: an annotator used as an outside target is
            # held out on every prompt, not merely excluded from this panel.
            in_panel=[v for rat,v in votes.items() if v and split_hash(rat)%3!=0]
            outside=[v for rat,v in votes.items() if v and split_hash(rat)%3==0]
            if len(in_panel)>=5 and outside:
                yield "CoVal-disjoint-rater-IDs",prompt,in_panel,outside
    for row in read_data(infinity):
        v=row["human_labels"]
        yield "INFINITY-ordinal",row["user_query"],v,None
        binary=[int(np.sign(x)) for x in v if x!=0]
        if len(binary)>=6:
            yield "INFINITY-nonneutral-binary",row["user_query"],binary,None


TRIPLES=list(itertools.combinations(range(5),3))
PANELS=list(itertools.combinations_with_replacement(GRADES,5))
BIN_STRENGTHS=list(itertools.combinations_with_replacement((1,2),3))
POS_COUNTS=np.array([[p.count(g) for g in GRADES] for p in PANELS])


def table_of_gates():
    # Each cell stores the probability that a gate outputs the indicated
    # direction for a fixed five-vote multiset. Tied triples are randomized.
    gates=np.zeros((len(PANELS),len(NAMES),2))
    binned=np.zeros((len(PANELS),len(BIN_STRENGTHS),2))
    for i,p in enumerate(PANELS):
        ranges=[p[t[-1]]-p[t[0]] for t in TRIPLES]
        closest=[t for t,w in zip(TRIPLES,ranges) if w==min(ranges)]
        for m,triples in enumerate([TRIPLES,closest]):
            for t in triples:
                scores=[p[j] for j in t]
                if min(scores)>0 or max(scores)<0:
                    direction=int(min(scores)>0)
                    w=1/len(triples)
                    gates[i,m,direction]+=w
                    if m==1:
                        grades_pos=tuple(sorted(abs(v) for v in scores))
                        j=BIN_STRENGTHS.index(grades_pos)
                        binned[i,j,direction]+=w
                        if all(v>0 for v in p) or all(v<0 for v in p):
                            gates[i,2,direction]+=w
                        else:
                            gates[i,3,direction]+=w
    return gates,binned


GATES,BINS=table_of_gates()


@functools.lru_cache(maxsize=12000)
def event_counts(counts, audit_counts):
    n=sum(counts)
    mass=np.array([math.prod(math.comb(a,b) for a,b in zip(counts,c))
                   for c in POS_COUNTS])/math.comb(n,5)
    if not np.isclose(mass.sum(),1):
        raise ValueError("Panel masses do not sum to one")
    if audit_counts is None:
        # Each sign's validation target excludes all five source votes.
        outside=np.stack([(sum(counts[:2])-POS_COUNTS[:,:2].sum(1))/(n-5),
                          (sum(counts[3:])-POS_COUNTS[:,3:].sum(1))/(n-5)],axis=1)
    else:
        outside=np.broadcast_to(np.array([sum(audit_counts[:2]),sum(audit_counts[3:])])/sum(audit_counts),
                                (len(PANELS),2))
    def totals(g):
        return np.stack([mass@g.sum(-1), mass@(g*outside[:,None,:]).sum(-1)],axis=-1)
    return totals(GATES),totals(BINS)


def point(terms):
    coverage=terms[:,0]
    precision=np.divide(terms[:,1],coverage,out=np.full(len(coverage),np.nan),where=coverage>0)
    return np.r_[coverage,precision,coverage[1]-coverage[0],
                 precision[1]-precision[0],precision[2]-precision[1]]


def strength_only(held_bins,cal_bins,needed):
    # Stronger control: rank the exact published sign-aligned strength triple
    # by its calibration-set external agreement. Randomize at a tied rank.
    total=held_bins[:,0].sum()
    if needed<=0 or total==0:
        return None
    prior=cal_bins[:,1].sum()/cal_bins[:,0].sum()
    predicted=(cal_bins[:,1]+prior)/(cal_bins[:,0]+1)
    rest=needed; correct=0.
    for rank in sorted(set(predicted),reverse=True):
        mask=predicted==rank
        c,y=held_bins[mask].sum(0)
        if c<=0:
            continue
        chosen=min(rest,c);correct+=chosen*y/c;rest-=chosen
        if rest<=1e-10:
            break
    return correct/needed


def compute(source):
    outputs={}
    for name,clusters in source.items():
        prompts=list(clusters)
        held=np.array([split_hash(p)%2==1 for p in prompts])
        v=np.stack([np.mean(clusters[p][0],axis=0) for p in prompts])
        bins=np.stack([np.mean(clusters[p][1],axis=0) for p in prompts])
        out={"total_prompts":len(prompts),"total_pairs":sum(len(clusters[p][0]) for p in prompts)}
        for label,use in [("all",np.ones(len(v),dtype=bool)),("heldout",held)]:
            data=v[use]; agg=data.mean(0); est=point(agg)
            # The corpus unit is the prompt. Its six pairwise projections stay together.
            rng=np.random.default_rng(20261212)
            reps=[]
            for _ in range(3000):
                reps.append(point(data[rng.integers(len(data),size=len(data))].mean(0)))
            ci=np.quantile(reps,[.025,.975],axis=0).T
            names=[s+"_coverage" for s in NAMES]+[s+"_agreement" for s in NAMES]+[
                "five_minus_three_coverage","five_minus_three_agreement","one_bit_gain_at_matched_coverage"]
            tab={k:dict(value=float(y),bootstrap_CI=z.tolist()) for k,y,z in zip(names,est,ci)}
            tab["prompts"]=int(use.sum())
            tab["positive_coverage_prompts_all5"]=int((data[:,2,0]>0).sum())
            if label=="heldout":
                estimate=strength_only(bins[held].sum(0),bins[~held].sum(0),v[held,:,0].sum(0)[2])
                tab["published_strength_only_at_matched_coverage"]=estimate
                tab["one_bit_gain_vs_strength_only"]=None if estimate is None else float(est[6]-estimate)
            tab["gate"]=bool(ci[8,0]>0 and ci[9,1]<0 and est[10]>=.05 and ci[10,0]>0
                             and est[2]>=.05 and tab["positive_coverage_prompts_all5"]>=15)
            out[label]=tab
        outputs[name]=out
    return outputs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coval",required=True,type=Path)
    p.add_argument("--infinity",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    source=collections.defaultdict(lambda:collections.defaultdict(lambda:[[],[]]))
    for name,group,votes,outside in source_rows(a.coval,a.infinity):
        counts=tuple(votes.count(g) for g in GRADES)
        others=None if outside is None else tuple(outside.count(g) for g in GRADES)
        g,b=event_counts(counts,others)
        source[name][group][0].append(g)
        source[name][group][1].append(b)
    result=compute(source)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,record in result.items():
        test=record["heldout"]
        print(k,record["total_pairs"],record["total_prompts"],test["prompts"],test["gate"],
              {n:round(test[n]["value"],4) for n in (
                  "random3_agreement","closest3_agreement","all5_agreement","all5_coverage","one_bit_gain_at_matched_coverage")},
              "gain_vs_strength",test["one_bit_gain_vs_strength_only"])

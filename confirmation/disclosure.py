"""Can omitted disagreement help a consumer that already sees the votes and a text judge?"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np

from disclosure_examples import disclosure_rows
from panel_size import GRADES, PANELS, POS_COUNTS, TRIPLES, split_hash
from infinity import read_data


def release_states():
    keys = []
    for index, panel in enumerate(PANELS):
        widths=[panel[t[-1]]-panel[t[0]] for t in TRIPLES]
        triples=[t for t,w in zip(TRIPLES,widths) if w==min(widths)]
        patterns=Counter(tuple(panel[i] for i in t) for t in triples)
        for triple,n in patterns.items():
            if not (min(triple)>0 or max(triple)<0):
                continue
            sign=1 if min(triple)>0 else -1
            count=sum(x*sign>0 for x in panel)
            neutral=panel.count(0)
            strength=tuple(sorted(abs(v) for v in triple))
            keys.append((index, np.array([sign,count,neutral,sum(panel)*sign]), strength, n/len(triples)))
    return keys


STATES=release_states()


def table_for_item(votes,reserved):
    counts=[votes.count(g) for g in GRADES]
    n=sum(counts)
    panel_mass=np.array([math.prod(math.comb(a,b) for a,b in zip(counts,c)) for c in POS_COUNTS])/math.comb(n,5)
    result=[]
    for index,vec,strength,chance in STATES:
        mass=chance*panel_mass[index]
        if mass<=0:continue
        sign,count,neutral,grade_sum=map(int,vec)
        if reserved is None:
            external=(sum(v*sign>0 for v in votes)-count)/(n-5)
        else:
            external=sum(v*sign>0 for v in reserved)/len(reserved)
        result.append((sign,strength,count,neutral,grade_sum,mass,mass*external))
    return result


def aggregate_items(coval_path,infinity_path):
    cv,inf=disclosure_rows(coval_path,infinity_path)
    raw_inf={(r["user_query"],r["response_1"],r["response_2"]):r for r in read_data(infinity_path)}
    data=defaultdict(dict)
    for row in cv:
        votes=row["raters"]
        data["CoVal"][row["id"]]=(row["group"],table_for_item(list(votes.values()),None))
        inside=[v for k,v in votes.items() if split_hash(k)%3!=0]
        outside=[v for k,v in votes.items() if split_hash(k)%3==0]
        if len(inside)>=5 and outside:
            data["CoVal-disjoint-raters"][row["id"]]=(row["group"],table_for_item(inside,outside))
    for row in inf:
        raw=raw_inf[row["prompt"],row["response_1"],row["response_2"]]
        votes=[-v for v in raw["human_labels"]]  # convert to positive=B
        data["INFINITY"][row["id"]]=(row["group"],table_for_item(votes,None))
    return data


def scores(path):
    with gzip.open(path,"rt") as f:
        return {r["id"]:r["margin"] for r in map(json.loads,f)}


def batch(items,margin):
    present=[k for k in items if k in margin]
    clusters=sorted(set(items[k][0] for k in present))
    counts=Counter(items[k][0] for k in present)
    grp={k:i for i,k in enumerate(clusters)}
    train=np.array([int(g[:16],16)%2==0 for g in clusters])
    # Quantiles are fixed from unlabeled fit scores in both orientations, never test scores.
    train_values=np.array([margin[k] for k in present if train[grp[items[k][0]]]])
    cuts=np.unique(np.quantile(np.r_[train_values,-train_values],[.2,.4,.6,.8]))
    keys={}; cells=defaultdict(lambda:np.zeros(2))
    for k in present:
        group,states=items[k]
        for sign,strength,count,neutral,grade_sum,n,y in states:
            bucket=int(np.searchsorted(cuts,sign*margin[k],side="right"))
            key=(strength, sign, bucket, count, neutral, grade_sum)
            index=keys.setdefault(key,len(keys))
            cells[grp[group],index]+=np.array([n,y])/counts[group]
    arrays=np.zeros((len(clusters),len(keys),2))
    for loc,v in cells.items():arrays[loc]=v
    return arrays[train],arrays[~train],list(keys),len(present)


def mapping(keys,func):
    parts=[func(k) for k in keys]
    ids={p:i for i,p in enumerate(sorted(set(parts)))}
    return np.array([ids[p] for p in parts])


def prob(train,groups,prior,strength=4):
    # Prior has a single value within each child bucket. Shrink sparse buckets.
    total=np.bincount(groups,weights=train[:,0])[groups]
    yes=np.bincount(groups,weights=train[:,1])[groups]
    return (yes+strength*prior)/(total+strength)


def matched_precision(test,estimates,budget):
    if budget<=0:return np.nan
    # Collapse tied scores so that random thinning treats identical bins equally.
    values,groups=np.unique(estimates,return_inverse=True)
    mass=np.bincount(groups,weights=test[:,0])[::-1]
    yes=np.bincount(groups,weights=test[:,1])[::-1]
    room=np.maximum(0,budget-(np.cumsum(mass)-mass))
    keep=np.minimum(room,mass)
    return np.dot(keep,np.divide(yes,mass,out=np.zeros_like(yes),where=mass>0))/budget


def score_cell(train,test,groups,all5):
    visible,scored,flag,direction,complete=groups
    overall=(train[:,1].sum()+.5)/(train[:,0].sum()+1)
    strength_only=prob(train,visible,overall)
    base=prob(train,scored,strength_only)
    plus=prob(train,flag,base)
    counts=prob(train,direction,plus)
    full=prob(train,complete,counts)
    n=test[:,0];y=test[:,1];total=n.sum()
    budget=n[all5].sum()
    methods=(strength_only,base,plus,counts,full)
    briers=[np.sum(n*p*p+y*(1-2*p))/total for p in methods]
    precisions=[matched_precision(test,p,budget) for p in methods]
    return np.r_[briers,precisions,briers[1]-briers[2],precisions[2]-precisions[1],budget,total]


def analyze(items,margin):
    tr,te,keys,n=batch(items,margin)
    groups=[mapping(keys,f) for f in (lambda k:k[:2], lambda k:k[:3],lambda k:(*k[:3],k[3]==5),
             lambda k:k[:5],lambda k:k)]
    all5=np.array([k[3]==5 for k in keys])
    est=score_cell(tr.sum(0),te.sum(0),groups,all5)
    rng=np.random.default_rng(20261212); bs=[]
    for _ in range(3000):
        # Frequency weights on complete prompt clusters for each independent split.
        a=np.bincount(rng.integers(len(tr),size=len(tr)),minlength=len(tr))
        b=np.bincount(rng.integers(len(te),size=len(te)),minlength=len(te))
        bs.append(score_cell(np.tensordot(a,tr,axes=1),np.tensordot(b,te,axes=1),groups,all5))
    bs=np.asarray(bs)
    metrics=["brier_"+m for m in ("strength","text_and_strength","plus_bit","all_direction_counts","full_counts_and_strength_sum")]
    metrics+=["precision_"+m for m in ("strength","text_and_strength","plus_bit","all_direction_counts","full_counts_and_strength_sum")]
    metrics+=["brier_gain_over_text_and_strength","precision_gain_over_text_and_strength"]
    out={"fit_prompts":len(tr),"test_prompts":len(te),"scored_pairs":n,
         "absolute_matched_coverage":float(est[-2]/len(te)),"eligible_unanimous_coverage":float(est[-1]/len(te))}
    for j,m in enumerate(metrics):
        out[m]={"value":float(est[j]),"bootstrap_CI":np.quantile(bs[:,j],[.025,.975]).tolist()}
    out["brier_gate"]=bool(out["brier_gain_over_text_and_strength"]["bootstrap_CI"][0]>0)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("coval","infinity","scores","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=["7B","sky"],required=True)
    args=p.parse_args()
    data=aggregate_items(args.coval,args.infinity)
    results={}
    for source,items in data.items():
        dataset="coval" if source.startswith("CoVal") else "infinity"
        margins=scores(args.scores/(dataset+"-"+args.model+".jsonl.gz"))
        results[source]=analyze(items,margins)
        print(source,results[source]["brier_gain_over_text_and_strength"],results[source]["precision_gain_over_text_and_strength"],flush=True)
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")

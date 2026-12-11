"""Estimate the reliability of a unanimous retained label on fresh test prompts."""
import argparse
from collections import Counter,defaultdict
import functools
import itertools
import json
import math
from pathlib import Path

import numpy as np

from panel_size import split_hash, read_data
from panel_checks import load_rows


def panel_probabilities(panel, outside):
    """Probability of gate and gate-plus-hit per validation method at fixed panel."""
    ids=list(itertools.combinations(range(len(panel)),3))
    span=[max(panel[i] for i in tri)-min(panel[i] for i in tri) for tri in ids]
    close=[tri for tri,w in zip(ids,span) if w==min(span)]
    result=np.zeros((4,2))
    for name,triangles in [(0,close),(2,ids)]:
        for t in triangles:
            v=[int(np.sign(panel[i])) for i in t]; w=1/len(triangles)
            if min(v)>0 or max(v)<0:
                result[name]+=w*np.array([1,outside[v[0]]])
            if name!=0:continue
            for i in range(3):
                first,second=v[(i+1)%3],v[(i+2)%3]
                if first==second and first:
                    result[1]+=(w/3)*np.array([1,v[i]==first])
            winner=int(np.sign(sum(v)))
            if winner:result[3]+=w*np.array([1,outside[winner]])
    return result


@functools.lru_cache(maxsize=None)
def small_panel(v):
    return sum(panel_probabilities(v[:i]+v[i+1:],
               {s:float(np.sign(v[i])==s) for s in [-1,1]})/len(v) for i in range(len(v)))


def large_panel(v):
    grades=(-2,-1,0,1,2)
    counts=Counter(v); n=len(v); result=np.zeros((4,2))
    for panel in itertools.combinations_with_replacement(grades,5):
        mult=Counter(panel)
        mass=math.prod(math.comb(counts[g],mult[g]) for g in grades)/math.comb(n,5)
        if not mass:continue
        outside={s:sum(counts[g]-mult[g] for g in grades if g*s>0)/(n-5) for s in [-1,1]}
        result+=mass*panel_probabilities(panel,outside)
    return result


def evaluate(grouped):
    records=list(grouped)
    use=np.array([split_hash(g)%2==0 for g in records])
    test=np.stack([np.mean(grouped[g],axis=0) for g,b in zip(records,use) if not b])
    train=np.stack([row for g,b in zip(records,use) if b for row in grouped[g]])
    fit=train.sum(0);cal=fit[:,1]/fit[:,0]
    ga=test.mean(0);truth=ga[0,1]/ga[0,0]
    risk=lambda p:p*p+(1-2*p)*truth
    rng=np.random.default_rng(20261212)
    bs=[]
    for _ in range(3000):
        sample=test[rng.integers(len(test),size=len(test))].sum(0)
        bs.append(sample[0,1]/sample[0,0])
    # One random source-panel realization and one target per calibration pair.
    # Columns are marginal design comparisons; budgets match within this audit.
    fit_runs=[]
    for _ in range(2000):
        u=rng.random((len(train),4))
        yes=(u<train[:,:,1]).sum(0)
        count=(u<train[:,:,0]).sum(0)
        fit_runs.append((yes+.5)/(count+1))
    fit_runs=np.asarray(fit_runs)
    labels=["blind_among_unanimous","inside_third_given_two","random_triple_unanimous","blind_without_unanimity_stratification"]
    return {"test_prompts":len(test),"calibration_pairs":len(train),"unanimous_coverage":ga[0,0],
            "reserved_voter_agreement":truth,"test_prompt_CI":np.quantile(bs,[.025,.975]).tolist(),
            "at_least_15_positive_test_prompts":int(sum(test[:,0,0]>0))>=15,
            "passes_unanimity_warning":bool(ga[0,0]>=.10 and sum(test[:,0,0]>0)>=15 and np.quantile(bs,.975)<.80),
            "predictors":{k:{"expected_panel_calibrated_confidence":float(cal[i]),
                             "test_Brier":float(risk(cal[i])),
                             "one_audit_trial_per_calibration_pair_mean_test_Brier":float(risk(fit_runs[:,i]).mean()),
                             "one_trial_Brier_simulation_percentiles":np.quantile(risk(fit_runs[:,i]),[.025,.975]).tolist()}
                          for i,k in enumerate(labels)}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for a in ("helpsteer","infinity","output"):p.add_argument("--"+a,type=Path,required=True)
    args=p.parse_args()
    data=defaultdict(lambda:defaultdict(list))
    for row in load_rows("preference",args.helpsteer):
        v=tuple(sorted(z["strength"] for z in row["all_preferences_unprocessed"]))
        if len(v)==5 and len(row["three_most_similar_preferences"])==3:
            data["HelpSteer2-four-plus-one"][row["prompt"]].append(small_panel(v))
    for row in read_data(args.infinity):
        data["INFINITY-five-plus-outside"][row["user_query"]].append(large_panel(row["human_labels"]))
    stats={k:evaluate(val) for k,val in data.items()}
    args.output.write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    for k,d in stats.items():print(k,d["reserved_voter_agreement"],d["test_prompt_CI"],d["passes_unanimity_warning"])

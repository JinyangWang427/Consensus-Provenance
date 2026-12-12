"""Offline consistency checks. Optional replay compares all regenerated evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from theory.forecast import estimate, only_joint
import numpy as np

SEALED="39a840e2df3c189a9cb2c80017d9e51b96d168e44327d838277690da52541b54"
FILES=("frontier","joint_audit","wiki_predictions","wiki_audit","wiki_crosscheck",
       "wiki_calibration","panel_transfer","full_panel","coverage_curve",
       "curve_replay","finite_two","gradient_audit","opposition","wiki_duplicates","threshold_two",
       "mixture_replay","panel_diagnostic","reddit_score_groups","reddit_two_workers","operational_audit")


def read(path):
    return json.loads(path.read_text())


def compare(a,b,key=""):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):
            raise ValueError("Keys disagree at "+key)
        for k in a:
            compare(a[k],b[k],key+"/"+k)
    elif isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):
            raise ValueError("Lengths disagree at "+key)
        for i,(u,v) in enumerate(zip(a,b)):
            compare(u,v,key+"/"+str(i))
    elif type(a) in (float,int) and type(b) in (float,int):
        if not math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8):
            raise ValueError(f"{key}: {a} vs {b}")
    elif a!=b:
        raise ValueError(f"{key}: {a!r} vs {b!r}")


def verify(directory):
    def record(name):
        return read(directory/(name+".json"))
    def check(x,y,atol=1e-12):
        np.testing.assert_allclose(x,y,atol=atol,rtol=0)
    digest=hashlib.sha256((directory/"wiki_predictions.json").read_bytes()).hexdigest()
    audit=record("wiki_audit")
    independent=record("wiki_crosscheck")
    seal=record("wiki_predictions")
    if not digest==SEALED==independent["prediction_sha256"]==audit["seal_sha256"]:
        raise ValueError("Wikipedia prediction digest mismatch")
    if not independent["masked_source_sha256"]==independent["unmasked_source_sha256"]==seal["source_sha256"]:
        raise ValueError("Reserved-label masking mismatch")
    for k,row in audit["cohorts"].items():
        other=independent["cohorts"][k]
        check(row["observed"],other["observed"])
        check(row["one_observed"],other["one_observed"])
        for method,tv in row["tv"].items():
            check(tv,other["tv"][method],2e-8)
            check(seal["cohorts"][k]["predictions"][method],other["predictions"][method],2e-8)
    tests=record("curve_replay")
    check(len(tests["cohorts"]),17)
    n=0
    for key,cohort in tests["cohorts"].items():
        for name,row in cohort["rules"].items():
            check(sum(row["predicted"]),1)
            check(sum(row["observed"]),1)
            for pref in ("","beta_"):
                diff=np.subtract(row[pref+"predicted"],row["observed"])
                check(.5*np.abs(diff).sum(),row[pref+"tv"])
            if name!="one_voter":
                spec=tests["policies"][name]
                forecast=estimate(cohort["histogram"],100*spec["worst_tv"])
                check(forecast["expected_coverage"],row["coverage"])
                check(forecast["forecast_0_1_2_opponents"],row["predicted"])
            n+=1
    check(n,119)
    post=record("opposition")
    for key,cohort in post["cohorts"].items():
        q=tests["cohorts"][key]["histogram"]
        for name,row in cohort.items():
            if name in ("exact","full"):
                check(row["observed"],tests["cohorts"][key]["rules"][name]["observed"])
            pool=row["observed"][2]+.5*row["observed"][1]
            check(pool**2,row["squared_mean"])
            check(row["excess_joint_opposition"],row["observed"][2]-pool**2)
            b={"exact":0,"finite_2pp":2,"finite_5pp":5,"full":100}[name]
            calc=estimate(q,b,finite=True)
            check(calc["forecast_0_1_2_opponents"],row["exchangeable"]["predicted"])
            check(calc["worst_population_tv_pp"],100*row["finite_radius"])
    check(record("wiki_duplicates")["analyses"]["drop_all_repeated"]["test"],19957)
    for key,cohort in record("finite_two")["cohorts"].items():
        for policy,row in cohort["rules"].items():
            check(row["integrated_tv"],tests["cohorts"][key]["rules"][policy]["tv"])
    for key,row in record("threshold_two")["cohorts"].items():
        q=tests["cohorts"][key]["histogram"]
        check(np.dot(q,row["threshold"]),row["coverage"])
        check(row["coverage"],tests["cohorts"][key]["rules"]["exact"]["coverage"])
        check(np.dot(row["threshold_observed"],[1,.5,0]),row["threshold_support"])
        check(row["threshold_support"]-row["exact_support"],row["support_difference"])
    mixture = record("mixture_replay")["cohorts"]
    diagnostics = record("panel_diagnostic")["cohorts"]
    if set(mixture)!=set(tests["cohorts"]) or set(mixture)!=set(diagnostics):
        raise ValueError("Cohort mismatch")
    for key,row in mixture.items():
        base = tests["cohorts"][key]
        q = np.asarray(base["histogram"])
        diag = diagnostics[key]
        law = np.asarray(diag["joint"])
        check(law.sum(1),q)
        residual = law-np.asarray(diag["exchangeable_same_totals"])
        check(diag["tv"],np.abs(residual).sum()/2)
        check(diag["exact_policy"]["identity_max_abs_error"],0)
        for fit in row["fitted"].values():
            check(fit["fitted_margins"],row["train_hist"],1e-8)
        for k,methods in row["policies"].items():
            ref = base["rules"][k]
            check(methods["formula"]["tv"],ref["tv"])
            check(methods["beta"]["tv"],ref["beta_tv"])
            for pred in methods.values():
                check(sum(pred["predicted"]),1)
                check(pred["tv"],np.abs(np.subtract(pred["predicted"],ref["observed"])).sum()/2)
        for midpoint in row["full_conditional"].values():
            l,u = midpoint["c_interval"]
            check(midpoint["radius"],(u-l)/2)
            check(midpoint["predicted"][2],(l+u)/2)
        scalar = row["only_joint"]
        d = q@[1,.6,0]
        check(scalar["coverage"],d)
        check(scalar["predicted"],q[2]/10/d)
        check(scalar["observed"],law[:,2]@[1,.6,0]/d)
        check(scalar["predicted"],only_joint(q)["forecast_joint_objections"])
    operation = record("operational_audit")
    for key,audit in operation["objection_capture"].items():
        reference = tests["cohorts"][key]["rules"]
        check(audit["full_joint"],reference["full"]["observed"][2])
        for name,rule in audit["rules"].items():
            d=rule["coverage"]
            check(rule["observed_kept_c"],reference["exact"]["observed"][2] if name=="exact"
                  else mixture[key]["only_joint"]["observed"])
            check(d*rule["observed_kept_c"]+(1-d)*rule["observed_excluded_c"],audit["full_joint"])
            check(rule["share_events_kept"]*audit["full_joint"],d*rule["observed_kept_c"])
            check(rule["predicted_retained_events_per_1000"],100*tests["cohorts"][key]["histogram"][2])
    matched=operation["worker_transfer"]["matched"]
    for row in matched.values():
        check([row["pairs"],row["posts"]],[100,35])
        for method in row["rules"].values():
            check(method["tv"],np.abs(np.subtract(method["predicted"],method["observed"])).sum()/2)
    check(sum(row["rules"]["full"]["signed"][1] for row in matched.values()),0)
    workers = record("reddit_two_workers")
    groups = record("reddit_score_groups")
    reddit = mixture[workers["cohort"]]
    for name,methods in reddit["policies"].items():
        check(groups["pooled"][name]["tv"]["point"],methods["formula"]["tv"])
        for k,label in (("formula","decoder"),("EM5","mixture5"),("beta","beta")):
            check(workers["point"][name][label+"_tv_pp"],100*methods[k]["tv"],1e-7)
        for model in groups["models"].values():
            rule = model["rules"][name]
            check(sum(rule[g]["tv"]["point"]*rule[g]["retained_weight"]["point"]
                      for g in ("low","high")),rule["weighted_group_tv"]["point"])
            check(rule["weighted_group_tv"]["point"]-methods["formula"]["tv"],
                  rule["weighted_minus_pooled_tv"]["point"])
    print("Verified mixtures, fixed-histogram bounds, scalar audit, exchangeability "
          "diagnostics, worker analyses, event capture and score groups.")
    for name,row in operation["matched_tv_absent_to_seen_minus_seen_to_absent"].items():
        check(row["tv_difference"],matched["absent_to_seen"]["rules"][name]["tv"]-
              matched["seen_to_absent"]["rules"][name]["tv"])
    g=record("gradient_audit")
    checks=g["meta"]["per_example_seed_index_relative_error_cosine"]
    check(len(checks),9)
    if any(e>=.002 or cos<=.99999 for _,_,e,cos in checks):
        raise ValueError("Per-example check failed")
    for name,row in g["one"].items():
        for k in row["mean"]:
            for measure,value in row["mean"][k].items():
                check(value,np.mean([s[k][measure] for s in row["by_seed"]]))
    print("Verified seal, masking, independent recomputation of three overlapping Wikipedia rows, "
          "119 policy evaluations, joint opposition, duplicate sensitivity, single draws and gradient checks.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path)
    args=p.parse_args()
    orig=ROOT/"results"
    verify(orig)
    if args.replay:
        for name in FILES:
            compare(read(orig/(name+".json")),read(args.replay/(name+".json")),name)
        compare(read(orig/"wiki_eligibility.json"),read(args.replay/"wiki/counts.json"))
        verify(args.replay)
        print("All regenerated files agree with the archived calculations.")

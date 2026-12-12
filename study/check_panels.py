"""Offline consistency checks. Optional replay compares all regenerated evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from theory.forecast import estimate
import numpy as np

SEALED="39a840e2df3c189a9cb2c80017d9e51b96d168e44327d838277690da52541b54"
FILES=("frontier","joint_audit","wiki_predictions","wiki_audit","wiki_crosscheck",
       "wiki_calibration","panel_transfer","full_panel","coverage_curve",
       "curve_replay","finite_two","gradient_audit","opposition","wiki_duplicates","threshold_two")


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
    g=record("gradient_audit")
    checks=g["meta"]["per_example_seed_index_relative_error_cosine"]
    check(len(checks),9)
    if any(e>=.002 or cos<=.99999 for _,_,e,cos in checks):
        raise ValueError("Per-example check failed")
    for name,row in g["one"].items():
        for k in row["mean"]:
            for measure,value in row["mean"][k].items():
                check(value,np.mean([s[k][measure] for s in row["by_seed"]]))
    print("Verified seal, masking, three independent human audit strata, "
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

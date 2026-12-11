"""Paired selective-calibration study. Bootstrap the fit prompts as well as the test prompts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, xlogy, xlog1py

THRESHOLD = .8
REPEATS = 3000
SEED = 20261212


def fit(margin, target, weight=None):
    if weight is None:
        weight = np.ones_like(margin)
    def gradient(beta):
        return np.dot(weight * margin, expit(beta * margin) - target)
    if gradient(0) >= 0:
        return 0.
    if gradient(8) <= 0:
        return 8.
    return brentq(gradient, 0, 8)


def inverse_majority_fit(x, target):
    def nll(b):
        p = expit(x * b)
        q = np.clip(p*p*(3-2*p), 1e-12, 1-1e-12)
        return -np.mean(xlogy(target,q)+xlog1py(1-target,-q))
    opt = minimize_scalar(nll, method="bounded", bounds=(0,8))
    return float(opt.x)


def group_weights(index, n, rng):
    return np.bincount(rng.integers(n, size=n), minlength=n)[index]


def summary(b_ret, b_raw, d, y, weight):
    agree = np.where(d > 0, y, np.where(d < 0, 1-y, 0.5))
    selected = b_ret * np.abs(d) >= np.log(4)
    original = b_raw * np.abs(d) >= np.log(4)
    def conditional(v, mask):
        w = weight * mask
        return np.dot(w, v)/w.sum() if w.sum() else np.nan
    def coverage(mask):
        return np.dot(weight, mask)/weight.sum()
    risk_delta = np.logaddexp(0,b_ret*d)-np.logaddexp(0,b_raw*d)-(b_ret-b_raw)*d*y
    return np.array([coverage(selected),coverage(original),coverage(selected)-coverage(original),
                     conditional(agree,selected),conditional(agree,original),
                     conditional(agree,selected & ~original),np.average(risk_delta,weights=weight)])


def clean(v):
    return float(v) if np.isfinite(v) else None


def evaluate(path):
    with gzip.open(path,"rt") as f:
        rows = [json.loads(line) for line in f]
    group = np.array([r["group"] for r in rows])
    train = np.array([int(g[:16],16)%2==0 for g in group])
    x = np.array([r["margin"] for r in rows])
    raw = np.array([r["raw"] for r in rows])
    retained = np.array([r["retained"] for r in rows])
    tr, te = x[train], x[~train]
    gtr, itr = np.unique(group[train], return_inverse=True)
    gte, ite = np.unique(group[~train], return_inverse=True)
    assert set(gtr).isdisjoint(gte)
    b_ret = fit(tr,retained[train])
    b_raw = fit(tr,raw[train])
    point = summary(b_ret,b_raw,te,raw[~train],np.ones_like(te))
    rng=np.random.default_rng(SEED)
    boot=[]
    for _ in range(REPEATS):
        wtr=group_weights(itr,len(gtr),rng)
        wte=group_weights(ite,len(gte),rng)
        b1=fit(tr,retained[train],wtr)
        b2=fit(tr,raw[train],wtr)
        boot.append(summary(b1,b2,te,raw[~train],wte))
    boot=np.stack(boot)
    metrics = ["retained_coverage","raw_coverage","coverage_gain","retained_external_agreement",
               "raw_external_agreement","extra_external_agreement","raw_target_nll_difference"]
    result = {"dataset":rows[0]["dataset"],"model":rows[0]["model"],"fit_pairs":int(train.sum()),
              "test_pairs":int((~train).sum()),"fit_prompts":len(gtr),"test_prompts":len(gte),
              "inverse_temperatures":{"retained":b_ret,"raw":b_raw}}
    for j, name in enumerate(metrics):
        finite=boot[:,j][np.isfinite(boot[:,j])]
        result[name]={"estimate":clean(point[j]),"bootstrap_CI":np.quantile(finite,[.025,.975]).tolist() if len(finite) else None,
                      "undefined_bootstrap":REPEATS-len(finite)}
    retmask=b_ret*abs(te)>=np.log(4)
    rawmask=b_raw*abs(te)>=np.log(4)
    result["acceptance_counts"]={"retained":int(retmask.sum()),"raw":int(rawmask.sum()),
                                 "extra_pairs":int((retmask & ~rawmask).sum()),
                                 "extra_prompts":len(set(group[~train][retmask & ~rawmask]))}
    result["primary_gate"]=bool(point[2]>=.05 and result["acceptance_counts"]["extra_prompts"]>=30
                                and result["coverage_gain"]["bootstrap_CI"][0]>0
                                and result["retained_external_agreement"]["undefined_bootstrap"]<.025*REPEATS
                                and result["retained_external_agreement"]["bootstrap_CI"][1]<THRESHOLD)
    result["raw_test_loss"]={}
    result["retained_test_loss"]={}
    scales={"retained":b_ret,"raw":b_raw}
    if rows[0]["dataset"]=="alpaca":
        scales["binary_iid_correction"]=inverse_majority_fit(tr,retained[train])
    for name,b in scales.items():
        p=expit(b*te)
        for lab,y in [("raw_test_loss",raw[~train]),("retained_test_loss",retained[~train])]:
            result[lab][name]={"NLL":float(np.mean(np.logaddexp(0,b*te)-b*te*y)),
                               "Brier_individual_vote":float(np.mean(p*p+(1-2*p)*y))}
        if name=="binary_iid_correction":
            result[name]={"slope":b,"coverage":float(np.mean(b*abs(te)>=np.log(4))),
                          "external_agreement":clean(summary(b,b,te,raw[~train],np.ones_like(te))[3])}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=[evaluate(p) for p in args.scores]
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for r in result:
        print(r["dataset"],r["model"],r["acceptance_counts"],r["retained_external_agreement"],r["primary_gate"])

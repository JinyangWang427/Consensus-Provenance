"""Retrospective operational checks for the two-vote audit.

Check what fraction of joint objections an identifiable release contains.
Also split validation workers by occurrence anywhere in the official train
file, without using training votes, and reverse the two roles on common items.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from curve_replay import DRAWS, ROOT, SEED, aggregate, close, prompt_joint, read
from full_panel import project
from reddit_two_workers import ballots

S = np.array([1., .4, .1])


def detection(hist, joint):
    """Uniform flagging at matched coverage keeps a fraction D of all events."""
    close(joint.sum(1),hist)
    full = joint[:,2].sum()
    out = {}
    for name,s in [('exact',S),('only_joint',np.array([1.,.6,0.]))]:
        d = hist@s
        kept = s@joint[:,2]
        out[name] = dict(coverage=d,observed_kept_c=kept/d,observed_excluded_c=(full-kept)/(1-d),
                         share_events_kept=kept/full,random_share_events_kept=d,
                         retained_events_per_1000=1000*kept,excluded_events_per_1000=1000*(full-kept),
                         predicted_retained_events_per_1000=100*hist[2])
    return dict(full_joint=full,rules=out)


def evaluate(samples,policies):
    q = samples[:,:,0]
    joint = samples[:,:,1:]
    close(q,joint.sum(2))
    out,errors = {},{}
    for name in ('exact','full'):
        s = np.array(policies[name]['policy'])
        d = q@s
        pred = project((q@policies[name]['decoder'])/d[:,None])
        obs = (s@joint)/d[:,None]
        close(pred.sum(1),1.)
        close(obs.sum(1),1.)
        err = pred-obs
        tv = np.abs(err).sum(1)/2
        errors[name] = tv
        out[name] = dict(coverage=d[0],predicted=pred[0].tolist(),observed=obs[0].tolist(),
                         tv=tv[0],signed=err[0].tolist(),
                         signed_95=np.quantile(err[1:],[.025,.975],axis=0).tolist(),
                         tv_95=np.quantile(tv[1:],[.025,.975]).tolist())
    return out,errors


def run(public,results):
    meta = read(ROOT/'study/inputs.json')
    train = public/'reddit-train.parquet'
    with train.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta[train.name]['sha256']:
            raise ValueError('Unrecognized Reddit train file')
    seen = {str(w) for w in pq.read_table(train,columns=['worker'])['worker'].to_pylist()
            if w is not None and str(w).strip()}
    test = ballots(public,'validation')
    rules = read(results/'curve_replay.json')['policies']
    diag = read(results/'panel_diagnostic.json')['cohorts']
    audit = {}
    for key in ('Wikimedia/all','Reddit/official/validation'):
        joint = np.asarray(diag[key]['joint'])
        audit[key] = detection(joint.sum(1),joint)

    def cohort(reverse,matched):
        items,held = [],{}
        source_ids,target_ids = set(),set()
        for key,(group,votes) in test.items():
            a = {k:v for k,v in votes.items() if (k in seen)!=reverse}
            b = {k:v for k,v in votes.items() if (k in seen)==reverse}
            if len(a)<5 or len(b)<(5 if matched else 2):
                continue
            source_ids.update(a)
            target_ids.update(b)
            items.append(dict(item=key,group=group,source=(len(a),sum(a.values()))))
            held[key] = len(b),sum(b.values())
        if source_ids & target_ids:
            raise ValueError('Workers overlap')
        x = prompt_joint(items,held)
        report,errors = evaluate(aggregate(x,DRAWS),rules)
        return (dict(pairs=len(items),posts=len(x),source_workers=len(source_ids),
                     held_workers=len(target_ids),rules=report),
                set(held),errors)
    out = {}
    for label,matched in [('eligible',False),('matched',True)]:
        a,keys,forward = cohort(False,matched)
        b,other,reverse = cohort(True,matched)
        if matched:
            if keys!=other or keys!=common:
                raise ValueError('The paired tests must have identical item rosters')
            # grouped() sorts post keys. aggregate() resets the same seed, so for
            # identical items every row compares exactly the same resampled posts.
            contrasts = {}
            for name in ('exact','full'):
                delta = reverse[name]-forward[name]
                contrasts[name] = dict(tv_difference=delta[0],
                                       paired_95=np.quantile(delta[1:],[.025,.975]).tolist())
        else:
            common=keys & other
        out[label] = dict(seen_to_absent=a,absent_to_seen=b)
    return dict(scope='Retrospective. Worker occurrence in the official train file only. '
                      'Absence does not establish recruitment time, skill or prior experience. '
                      'Validation pairs can overlap earlier tests. No fitting.',
                sampling='Equal posts then equal eligible pairs. Integrate all ballot and selection '
                         'draws. Eligibility requires 5 source and 2 reserved workers. Matched '
                         'uses 5 or more on each side and the same posts and items in both directions. '
                         'Paired prompt resampling fixes worker identities and uses central 95% ranges.',
                units='Probabilities except explicit per-1000 counts. Signed means predicted minus observed.',
                seed=SEED,draws=DRAWS,objection_capture=audit,worker_transfer=out,
                matched_tv_absent_to_seen_minus_seen_to_absent=contrasts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,default=ROOT/'data/public')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path,default=ROOT/'results/operational_audit.json')
    args=parser.parse_args()
    args.out.write_text(json.dumps(run(args.public,args.results),indent=2,allow_nan=False)+'\n')

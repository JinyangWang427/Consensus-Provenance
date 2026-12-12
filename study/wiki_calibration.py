"""Post hoc calibration on extra training-source votes in the Wikimedia archive.

For each arm, fit a conditional distribution of future dissent using all
disjoint 5+2 samples within a training comment. Aggregate over the test-source
margin histogram. No reserved vote is used to fit or select a prediction.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


SEED = 792881
REPS = 2000
ORDER = np.arange(6)
J = np.minimum(ORDER, 5-ORDER)
FOLD = np.eye(3)[J]
KEEP = np.array([1., .4, .1])[J]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0)


@lru_cache(maxsize=None)
def panel(n, y):
    if n < 5 or not 0 <= y <= n:
        raise ValueError('Invalid panel counts')
    return np.array([comb(y, k)*comb(n-y, 5-k)/comb(n, 5) for k in range(6)])


@lru_cache(maxsize=None)
def joint(n, y):
    """Rows are five-person yes counts. Columns count the other two dissenters."""
    if n < 7:
        raise ValueError('Need seven distinct source workers')
    mat = np.zeros((6, 3))
    for k in range(6):
        for t in range(3):
            # t counts yes votes in the two-person sample.
            if k+t > y or 7-k-t > n-y:
                continue
            count = (comb(y, k)*comb(n-y, 5-k)
                     * comb(y-k, t)*comb(n-y-5+k, 2-t))
            # Cross-check by choosing seven first and partitioning these seven.
            seven = (comb(y, k+t)*comb(n-y, 7-k-t)
                     * comb(k+t, k)*comb(7-k-t, 5-k))
            if count != seven:
                raise ArithmeticError('Two orders of drawing 5+2 disagree')
            mat[k, t if k < 3 else 2-t] = count/(comb(n, 5)*comb(n-5, 2))
    close(mat.sum(axis=1), panel(n, y))
    return mat


def fit(rows):
    # Average the joint law, not the individual conditional probabilities.
    # Each comment has equal weight regardless of the total number of ballots.
    sizes = Counter((r['n'],r['yes']) for r in rows)
    freq = sum(amount*joint(n, y) for (n, y),amount in sizes.items())/len(rows)
    close(freq.sum(), 1.)
    pooled = FOLD.T @ freq
    if np.any(freq.sum(1) <= 0):
        raise ValueError('No training mass for a signed count')
    margin = pooled/pooled.sum(axis=1, keepdims=True)
    signed = freq/freq.sum(axis=1, keepdims=True)
    close((pooled.sum(1)*KEEP[:3]) @ margin, (freq.sum(1)*KEEP) @ signed)
    return margin, signed, freq.sum(1)


def train_and_forecast(data, frozen):
    path = data/'source.jsonl'
    if digest(path)!=frozen['source_sha256']:
        raise ValueError('Source digest differs from frozen study')
    records = list(map(json.loads,path.read_text().splitlines()))
    if any(r.keys()!={'n','yes','item','split','sample','held_n'} for r in records):
        raise ValueError('Only separated source entries are permitted')
    output = {}
    for name, original in frozen['cohorts'].items():
        cohort = [r for r in records if name=='all' or r['sample']==name]
        train = [r for r in cohort if r['split']=='train' and r['n']>=7]
        test = [r for r in cohort if r['split']=='test']
        if len(test)!=original['test'] or len(train)>=original['fit']:
            raise ValueError('Unexpected study sizes')
        if {r['item'] for r in train} & {r['item'] for r in test}:
            raise ValueError('Training and test comments overlap by ID')
        margin, signed, qtrain = fit(train)
        q = np.array([panel(r['n'],r['yes']) for r in test])
        close(q.mean(axis=0) @ FOLD,original['histogram'])
        masses = q*KEEP
        avg = masses.mean(axis=0)
        close(avg.sum(),original['coverage'])
        h = avg/avg.sum()
        sealed = np.array(original['predictions']['hidden_two'])
        close(h @ FOLD,sealed)
        maps = {'hidden_two':FOLD, 'margin':FOLD @ margin, 'direction_margin':signed}
        predictions = {key:(h @ val).tolist() for key,val in maps.items()}
        close(sealed @ margin,predictions['margin'])
        forecasts = {
            'test':len(test), 'train_eligible_for_original_study':original['fit'],
            'train_with_seven_source_votes':len(train),
            'training_source_votes':sum(r['n'] for r in train),
            'available_source_votes_beyond_five':sum(r['n']-5 for r in train),
            'train_distribution_by_yes_count':qtrain.tolist(),
            'calibration_by_minority_count':margin.tolist(),
            'calibration_by_yes_count':signed.tolist(),
            'test_retained_fraction_by_yes_count':h.tolist(),
            'coverage':float(avg.sum()), 'predictions':predictions,
        }
        output[name] = (test, masses, maps, forecasts)
    return output


def incidence(test, target):
    people = sorted({w for r in test for w in target[r['item']]})
    ids = {w:i for i,w in enumerate(people)}
    rows, columns, votes = [], [], []
    for i,r in enumerate(test):
        ballots = target[r['item']]
        if len(ballots)!=r['held_n'] or len(ballots)<2:
            raise ValueError('Reserved roster mismatch')
        for w,b in ballots.items():
            rows.append(i)
            columns.append(ids[w])
            votes.append(b)
    values = np.array(votes,dtype=float)
    shape = (len(test), len(people))
    return tuple(csr_matrix((val,(rows,columns)),shape=shape) for val in (values,1-values))


def test_scores(mass, maps, vote_matrices, weights, pw):
    # Inside a comment sample a distinct pair with probability proportional to
    # the product of the two worker weights. Outside it, weight comments equally.
    yes,no = vote_matrices
    y,n = yes @ weights,no @ weights
    both_yes = y*y - yes @ (weights*weights)
    both_no = n*n - no @ (weights*weights)
    disagree = 2*y*n
    denom = both_yes+both_no+disagree
    if (denom<=0).any():
        raise ArithmeticError('Invalid pair weights')
    neg = mass[:,:3].sum(axis=1)
    pos = mass[:,3:].sum(axis=1)
    x = (pw/denom).T
    hits = (x*both_no.T) @ neg + (x*both_yes.T) @ pos
    split = (x*disagree.T) @ (pos+neg)
    misses = (x*both_yes.T) @ neg + (x*both_no.T) @ pos
    hist = pw.T @ mass
    d = hist.sum(axis=1,keepdims=True)
    observed = np.column_stack((hits, split, misses))/d
    close(observed.sum(1),1.)
    return observed, {k:0.5*np.abs((hist/d)@v-observed).sum(1) for k,v in maps.items()}


def audit(test, mass, maps, forecasts, held, check):
    n = len(test)
    incidence_pair = incidence(test, held)
    nw = incidence_pair[0].shape[1]
    unit = np.ones((nw,1))
    observed, losses = test_scores(mass,maps,incidence_pair,unit,np.ones((n,1)))
    close(observed[0],check['observed'])
    close(losses['hidden_two'][0],check['tv']['hidden_two'])
    forecasts.update(observed=observed[0].tolist(),tv={k:float(v[0]) for k,v in losses.items()})
    rng = np.random.default_rng(SEED)
    for mode in ('comments','crossed'):
        draws = {k:[] for k in maps}
        for _ in range(REPS//25):
            if mode=='comments':
                ww = unit
                choices = rng.integers(n,size=(25,n))
                pw = np.stack([np.bincount(s,minlength=n) for s in choices],axis=1).astype(float)
            else:
                ww = rng.exponential(size=(nw,25))
                pw = rng.exponential(size=(n,25))
            _, sample = test_scores(mass,maps,incidence_pair,ww,pw)
            for k,v in sample.items():
                draws[k].extend(v.tolist())
        scores = {k:np.array(values) for k,values in draws.items()}
        close(np.quantile(scores['hidden_two'],.95),check[mode]['q95_tv'])
        forecasts[mode] = {
            'q95_tv':{k:float(np.quantile(v,.95)) for k,v in scores.items()},
            'hidden_minus_baseline_tv_95':{
                k:np.quantile(scores['hidden_two']-v,[.025,.975]).tolist()
                for k,v in scores.items() if k!='hidden_two'
            },
        }
    return forecasts


def run(data, seal, original):
    frozen = json.loads(seal.read_text())
    forecast_batches = train_and_forecast(data, frozen)
    # All fit and prediction operations have finished before any outcome file is read.
    held = json.loads((data/'reserved.json').read_text())
    ref = json.loads(original.read_text())
    if ref['seal_sha256']!=digest(seal) or ref['seed']!=SEED or ref['replicates']!=REPS:
        raise ValueError('Reference audit mismatch')
    if set(held)!={r['item'] for r in forecast_batches['all'][0]}:
        raise ValueError('Unexpected target set')
    return {
        'scope':'Post hoc comparison on the existing source and test splits. '
                'Each stratum uses its own training comments. Fitting needs at least seven distinct '
                'source votes on each eligible training comment. It uses all disjoint five-plus-two '
                'partitions at equal initial weight per comment. No reserved ballot enters fitting. '
                'Source pools and fitted tables remain fixed in both sensitivity calculations. '
                'Intervals omit training sample variation and do not establish transport to a new workforce.',
        'mapping':'Rows use minority counts 0,1,2 or yes counts 0 through 5. Columns count '
                  'zero, one or two people opposing the five-voter majority. '
                  'The margin model sees only retained margin proportions at test time. '
                  'The signed model also requires the majority direction, recovered from the pinned sources.',
        'checks':'Two exact counts of each disjoint assignment agree. The unsigned histogram, release '
                 'coverage, observations and reference tail errors reproduce the sealed study and its audit.',
        'source_sha256':frozen['source_sha256'], 'seal_sha256':digest(seal),
        'audit_sha256':digest(original), 'reserved_sha256':digest(data/'reserved.json'),
        'replicates':REPS, 'seed':SEED,
        'cohorts':{k:audit(*args,held,ref['cohorts'][k]) for k,args in forecast_batches.items()},
    }


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--seal',type=Path,default=Path('results/wiki_predictions.json'))
    parser.add_argument('--audit',type=Path,default=Path('results/wiki_audit.json'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    result = run(args.data,args.seal,args.audit)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for key,row in result['cohorts'].items():
        print(key,row['train_with_seven_source_votes'],row['tv'],row['crossed']['hidden_minus_baseline_tv_95'])

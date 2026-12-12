"""Retrospective two-reserved-person comparison on existing archives.

Integrate over all five-person panels and the release coin. Every comparison
uses the same selected pairs and weights for each method. Fit the prior on
separate source prompts, before any release. No raw text or worker IDs leave
the local input directories.
"""
import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln

from community_forecast import LANGUAGES, eligible, sources
from estimation import beta_binomial, source_hist
from forecast import split

S = np.array([1., .4, .1])
SEED = 709143
DRAWS = 3000


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        yield from map(json.loads,stream)


def grouped(rows):
    cells = defaultdict(list)
    for group,x in rows:
        cells[group].append(x)
    return np.stack([np.mean(cells[k],axis=0) for k in sorted(cells)])


def predict(train):
    x = grouped((group,source_hist(source,5)) for group,source in train)
    hist = x.mean(axis=0)
    j = np.arange(3)
    def objective(log_alpha):
        a = np.exp(log_alpha)
        return -hist@(betaln(5-j+a,j+a)-betaln(a,a))
    fit = minimize_scalar(objective,bounds=(-9,10),method='bounded')
    if not fit.success:
        raise ArithmeticError('Beta-binomial fit failed')
    a = float(np.exp(fit.x))
    post,other = j+a,5-j+a
    beta = np.stack([other*(other+1),2*other*post,post*(post+1)],axis=1)/((5+2*a)*(6+2*a))
    np.testing.assert_allclose(beta[:,0]+beta[:,1]/2,beta_binomial(5,hist),rtol=0,atol=1e-8)
    p = j/5
    methods = {
        'hidden_two':np.eye(3),
        'raw_share':np.stack([(1-p)**2,2*p*(1-p),p**2],axis=1),
        'panel_without_replacement':np.stack([(5-j)*(4-j),2*(5-j)*j,j*(j-1)],axis=1)/20,
        'winner':np.tile(np.array([1.,0.,0.]),(3,1)),
        'beta_binomial':beta,
    }
    tables = np.stack(list(methods.values()))
    np.testing.assert_allclose(tables.sum(axis=-1),1.,rtol=0,atol=1e-12)
    return a,list(methods),tables


def pair(source,held):
    n,b = source
    total,yes = held
    if n<5 or total<2 or not 0<=b<=n or not 0<=yes<=total:
        raise ValueError('Unexpected ballot counts')
    hist,truth = np.zeros(3),np.zeros(3)
    for k in range(6):
        j = min(k,5-k)
        mass = comb(b,k)*comb(n-b,5-k)/comb(n,5)*S[j]
        against = total-yes if k>2 else yes
        hist[j] += mass
        for h in range(3):
            truth[h] += mass*comb(against,h)*comb(total-against,2-h)/comb(total,2)
    np.testing.assert_allclose(hist,source_hist(source,5)*S,rtol=0,atol=1e-12)
    np.testing.assert_allclose(hist.sum(),truth.sum(),rtol=0,atol=1e-12)
    return np.r_[hist,truth]


def compare(test,train):
    if {g for g,_,_ in test} & {g for g,_ in train}:
        raise ValueError('Training and evaluation prompts overlap')
    filtered = [(g,s,h) for g,s,h in test if h[0]>=2]
    meta = {'original_pairs':len(test),'excluded_fewer_than_two':len(test)-len(filtered),
            'pairs':len(filtered),'prompts':len({g for g,_,_ in filtered}),
            'beta_fit_pairs':len(train),'beta_fit_prompts':len({g for g,_ in train})}
    if not filtered:
        return dict(meta,reason='No pair with five source votes and two reserved votes.')
    a,names,tables = predict(train)
    x = grouped((g,pair(s,h)) for g,s,h in filtered)
    if len(x)>1:
        rng = np.random.default_rng(SEED)
        boot = [x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(DRAWS//100)]
        data = np.vstack([x.mean(axis=0),*boot])
    else:
        data = x
    coverage = data[:,:3].sum(axis=1)
    observed = data[:,3:]/coverage[:,None]
    forecast = np.einsum('ij,ajk->iak',data[:,:3]/coverage[:,None],tables)
    diff = forecast-observed[:,None,:]
    tv = np.sum(np.abs(diff),axis=-1)/2
    np.testing.assert_allclose(tv,np.abs(diff).max(axis=-1),rtol=0,atol=1e-12)
    def interval(values):
        if len(x)==1:
            return None
        return np.quantile(values[1:],[.025,.975],axis=0).tolist()
    methods = {}
    for i,name in enumerate(names):
        methods[name] = {
            'forecast':forecast[0,i].tolist(),
            'signed_error':diff[0,i].tolist(),
            'signed_error_prompt_95':interval(diff[:,i]),
            'tv':float(tv[0,i]),
            'tv_prompt_95':interval(tv[:,i]),
            'tv_prompt_upper95':float(np.quantile(tv[1:,i],.95)) if len(x)>1 else None,
            'hidden_minus_method_tv_prompt_95':interval(tv[:,0]-tv[:,i]) if i else None,
        }
    return dict(meta,beta_alpha=a,coverage=float(coverage[0]),coverage_prompt_95=interval(coverage),
                observed=observed[0].tolist(),observed_prompt_95=interval(observed),methods=methods)


def archives(data,dpo):
    held = read(data/'audit-counts.json')
    rows = defaultdict(list)
    index = {}
    for row in lines(data/'independent-source.jsonl'):
        if set(row)!={'item','group','dataset','mode','source'} or row['mode']=='all':
            raise ValueError('Unpooled source rows required')
        if row['source'][0]<5:
            continue
        item,group = row['item'],row['group']
        rows[row['dataset'],row['mode'],split(group)].append((group,row['source'],held[item]))
        if row['dataset']=='Reddit' and row['mode']=='reserved':
            if item in index:
                raise ValueError('Repeated source item')
            index[item] = row
    out = {}
    for key,ref in read(data/'retention_audit.json').items():
        ds,mode,f = key.split('/')
        fold = int(f.removeprefix('fold'))
        test = rows[ds,mode,fold]
        train = [(g,s) for g,s,_ in rows[ds,mode,1-fold]]
        if len(test)!=ref['pairs'] or len({g for g,_,_ in test})!=ref['prompts']:
            raise ValueError(f'Unexpected test eligibility for {key}')
        out[key] = compare(test,train)
    # Rejoin independently reconstructed official test records by item and prompt.
    targets = read(dpo/'held.json')
    official = {r['item']:r['group'] for r in lines(dpo/'test.jsonl')}
    train = {r['item']:r['group'] for r in lines(dpo/'train_17.jsonl')}
    if (set(official)!=set(targets) or train.keys()&official.keys() or
        train.keys()|official.keys()!=index.keys() or len(official)!=835 or len(train)!=1083):
        raise ValueError('Official train/validation roster mismatch')
    for k,g in {**train,**official}.items():
        if index[k]['group']!=g or (k in official and held[k]!=targets[k]):
            raise ValueError('Disagreement between archive and independently reconstructed official votes')
    result = compare([(g,index[k]['source'],targets[k]) for k,g in official.items()],
                     [(g,index[k]['source']) for k,g in train.items()])
    out['Reddit/official/validation'] = result
    return out


def community(packets):
    source,roster = sources(packets)
    held = read(packets/'reserved.json')
    out = {}
    for lang in LANGUAGES:
        train = [(r['group'],(r['n'],r['yes'])) for r in source.values()
                 if r['lang']==lang and r['fit'] and r['n']>=5]
        test = []
        for key,row in eligible(source,roster,lang).items():
            votes = held[key]
            if sorted(votes)!=roster[key]['workers'] or not set(votes.values())<={0,1}:
                raise ValueError('Reserved focal ballot roster mismatch')
            test.append((row['group'],(row['n'],row['yes']),(len(votes),sum(votes.values()))))
        out['Community/'+lang] = compare(test,train)
    return out


def run(data,dpo,packets):
    groups = {**archives(data,dpo),**community(packets)}
    if len(groups)!=15:
        raise ValueError('Unexpected number of cohorts')
    return {
        'scope':'Secondary retrospective analysis. Cohorts overlap. Official validation reuses Reddit pairs. '
                'SummEval compares different populations. Community conditions on choosing one of two '
                'focal options from a four-option menu.',
        'ballot_order':'Zero, one, two people opposing the observed five-voter majority.',
        'sampling':'Equal prompts then equal eligible pairs, uniform distinct five-person source panel, '
                   'independent release coin, uniform pair of distinct reserved voters. Integrate exactly. '
                   'The symmetric beta prior uses all eligible five-vote source panels of the other prompt '
                   'fold, or official training data for the official Reddit split.',
        'intervals':'Paired prompt percentile sensitivity ranges. The prior and both worker pools are fixed. '
                    'Prompt 95 uses the central 95 percent. Upper95 is the 95th percentile. A single prompt '
                    'does not support a prompt interval. All rates and TV values use the unit scale.',
        'replicates':DRAWS,'seed':SEED,'retention':S.tolist(),'cohorts':groups
    }


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','dpo','packets','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.data,a.dpo,a.packets),indent=2,allow_nan=False)+'\n')

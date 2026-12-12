"""Post hoc full-retention forecasts of dissent by two reserved voters."""
import argparse
import json
from pathlib import Path

import numpy as np

from estimation import analytic_rules
from finite_archive import cohorts
from panel_transfer import DRAWS, SEED, grouped, lines, predict, read
from wiki_forecast import FOLD, fit_beta, panels, predictors, source, stats

SUPPORT = analytic_rules(5)['minimax_counts']
Z = np.array([0., 1/5, 3/10])


def rows(data, dpo, packets, wiki):
    """Return source-only fits, eligible source rows and separate reserved counts."""
    for key, test, train, held, _ in cohorts(data, packets):
        if key.startswith('Community/'):
            ballots = read(packets/'reserved.json')
            if any(not set(ballots[r['item']].values()) <= {0,1} for r in test):
                raise ValueError('Invalid focal ballot')
        yield key, test, train, held, None

    index = {r['item']: r for r in lines(data/'independent-source.jsonl')
             if r['dataset']=='Reddit' and r['mode']=='reserved' and r['source'][0]>=5}
    reserved = read(dpo/'held.json')
    archive = read(data/'audit-counts.json')
    def official(filename):
        ids = {r['item']:r['group'] for r in lines(dpo/filename)}
        if any(index[k]['group']!=g for k,g in ids.items()):
            raise ValueError('Reddit prompt mismatch')
        return ids
    train, test = official('train_17.jsonl'), official('test.jsonl')
    if (len(test)!=835 or len(train)!=1083 or test.keys()!=reserved.keys()
            or test.keys() | train.keys() != index.keys() or test.keys() & train.keys()
            or any(reserved[k]!=archive[k] for k in test)):
        raise ValueError('Reddit roster or ballot mismatch')
    yield ('Reddit/official/validation', [index[k] for k in test],
           [index[k] for k in train], reserved, None)

    records = source(wiki/'source.jsonl')
    ballots = read(wiki/'reserved.json')
    counts = {}
    for r in records:
        if r['split']=='test':
            votes = ballots[r['item']]
            if len(votes)!=r['held_n'] or not set(votes.values()) <= {0,1}:
                raise ValueError('Wikimedia reserved roster or ballot mismatch')
            counts[r['item']] = len(votes),sum(votes.values())
        r['source'] = r['n'],r['yes']
        r['group'] = r['item']
    for sample in ('all','blocked','random'):
        sub = [r for r in records if sample=='all' or r['sample']==sample]
        train = [r for r in sub if r['split']=='train']
        test = [r for r in sub if r['split']=='test']
        yield 'Wikimedia/'+sample, test, train, counts, fit_beta(stats(train))


def prompt_law(test, held):
    """Integrate over all five-source and two-reserved subsets before resampling."""
    n, y = np.asarray([r['source'] for r in test]).T
    p = panels(n,y)
    m, a = np.asarray([held[r['item']] for r in test]).T
    if np.any((m<2) | (a<0) | (a>m)):
        raise ValueError('Need two reserved ballots')
    b = m-a
    yes_wins = np.stack([a*(a-1), 2*a*b, b*(b-1)], axis=1)/(m*(m-1))[:,None]
    observed = (p[:,3:].sum(1,keepdims=True)*yes_wins
                + p[:,:3].sum(1,keepdims=True)*yes_wins[:,::-1])
    np.testing.assert_allclose(observed.sum(1), 1., rtol=0, atol=1e-12)
    values = np.column_stack([p@FOLD, observed])
    return grouped((r['group'], v) for r,v in zip(test,values))


def project(v):
    """Euclidean projection of each row onto the probability simplex."""
    ranked = np.sort(v,axis=1)[:,::-1]
    gaps = (ranked.cumsum(axis=1)-1)/np.arange(1, v.shape[1]+1)
    rho = (ranked>gaps).sum(1)-1
    threshold = gaps[np.arange(len(v)),rho]
    return np.maximum(v-threshold[:,None], 0.)


def compare(test, train, held, alpha):
    if {r['group'] for r in train} & {r['group'] for r in test}:
        raise ValueError('Overlapping prompts')
    eligible = [r for r in test if held[r['item']][0]>=2]
    meta = dict(original_pairs=len(test), excluded_fewer_than_two=len(test)-len(eligible),
                pairs=len(eligible), prompts=len({r['group'] for r in eligible}),
                beta_fit_pairs=len(train), beta_fit_prompts=len({r['group'] for r in train}))
    if not eligible:
        return dict(meta, reason='No pair with five source votes and two reserved votes.')
    if alpha is None:
        alpha,_,_ = predict([(r['group'],r['source']) for r in train])
    x = prompt_law(eligible,held)
    rng = np.random.default_rng(SEED)
    boot = [x[rng.integers(len(x),size=(min(25,DRAWS-i),len(x)))].mean(1)
            for i in range(0,DRAWS,25)]
    data = np.vstack([x.mean(0), *boot])
    q, observed = data[:,:3],data[:,3:]
    r,z = q@SUPPORT, q@Z
    raw = np.column_stack([r-z,2*z,1-r-z])
    outside = (raw < -1e-12).any(axis=1)
    projected = project(raw)
    half_l1 = np.abs(raw-observed).sum(1)/2
    if np.any(np.abs(projected-observed).sum(1)/2 > half_l1+1e-12):
        raise ArithmeticError('Projection increased total variation')
    forecasts = {'minimax': projected}
    forecasts.update({name:q@table for name,table in predictors(alpha).items() if name!='hidden_two'})
    np.testing.assert_allclose(forecasts['without_replacement'][:,1],2*z,rtol=0,atol=1e-12)
    def interval(v):
        return np.quantile(v[1:], [.025,.975], axis=0).tolist()
    methods = {}
    minimax_tv = np.abs(projected-observed).sum(1)/2
    for name,law in forecasts.items():
        np.testing.assert_allclose(law.sum(1),1.,rtol=0,atol=1e-11)
        if np.any(law<-1e-12):
            raise ArithmeticError('Invalid probability')
        diff = law-observed
        tv = np.abs(diff).sum(1)/2
        np.testing.assert_allclose(tv, np.abs(diff).max(1),rtol=0,atol=1e-11)
        methods[name] = dict(forecast=law[0].tolist(), signed_error=diff[0].tolist(),
                             signed_error_prompt_95=interval(diff), tv=float(tv[0]),
                             tv_prompt_95=interval(tv), tv_prompt_upper95=float(np.quantile(tv[1:],.95)),
                             minimax_minus_method_tv_prompt_95=interval(minimax_tv-tv) if name!='minimax' else None)
    return dict(meta, beta_alpha=alpha, coverage=1., histogram=q[0].tolist(),
                observed=observed[0].tolist(), observed_prompt_95=interval(observed),
                support=float(r[0]), z=float(z[0]), unprojected=raw[0].tolist(),
                outside_simplex=bool(outside[0]), bootstrap_fraction_outside=float(outside[1:].mean()),
                unprojected_half_l1=float(half_l1[0]), methods=methods)


def run(data, dpo, packets, wiki):
    out = {name:compare(test,train,held,alpha)
           for name,test,train,held,alpha in rows(data,dpo,packets,wiki)}
    if len(out)!=18 or out['Wikimedia/all']['pairs']!=19995 or out['Wikimedia/all']['beta_fit_pairs']!=55001:
        raise ValueError('Unexpected cohort eligibility')
    return {
        'scope':'Post hoc retrospective comparison at full retention. Cohorts overlap. '
                'Wikimedia all contains blocked and random comments. Reddit official reuses pairs from both folds. '
                'SummEval compares crowd and expert populations. Community conditions on focal votes.',
        'ballot_order':'Zero, one, two people opposing the observed five-person majority.',
        'sampling':'Uniform prompt, uniform eligible item, uniform five distinct source votes, '
                   'uniform two distinct reserved votes. Integrate subsets exactly. No rejection. '
                   'Beta uses separate training prompts for each archive and cohort.',
        'estimation':'Apply R and z to the aggregate histogram then project (R-z,2z,1-R-z) '
                     'onto the simplex by Euclidean distance. Repeat the projection for each bootstrap replicate.',
        'support_weights':SUPPORT.tolist(), 'z_weights':Z.tolist(),
        'intervals':'Paired prompt percentile sensitivity ranges conditional on fixed worker pools and priors. '
                    'The upper95 field is the empirical 95th percentile, not a simultaneous confidence bound.',
        'seed':SEED, 'replicates':DRAWS, 'cohorts':out,
    }


def table(out):
    order = [
        ('Wikimedia/all','Wikimedia all'),('Wikimedia/blocked','Wikimedia blocked'),
        ('Wikimedia/random','Wikimedia random'),None,
        ('Reddit/reserved/fold0','Reddit fold 0'),('Reddit/reserved/fold1','Reddit fold 1'),
        ('Reddit/official/validation','Reddit official'),None,
        *((x+'/reserved/fold1',x) for x in ['CoVal','DICES-350','DICES-990']),None,
        *((x+'/crowd-to-expert/fold1',x) for x in ['SummEval-3','SummEval-4','SummEval-5']),None,
        *((f'Community/{k}',v) for k,v in zip(['en','fr','hi','it','pt'],
                                               ['English','French','Hindi','Italian','Portuguese'])),
    ]
    tex = [r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{2.2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrccccc@{}}
\toprule
 & & & \multicolumn{5}{c}{Total variation (estimate / bootstrap 95th percentile)}\\
\cmidrule(lr){4-8}
Cohort & Prompts & Items & Minimax & Beta & Share & Panel & Winner\\
\midrule"""]
    for entry in order:
        if entry is None:
            tex.append(r'\midrule')
            continue
        key,name = entry
        cohort = out['cohorts'][key]
        cells = [name, f"{cohort['prompts']:,}", f"{cohort['pairs']:,}"]
        for method in ['minimax','fitted_beta','raw_share','without_replacement','winner']:
            m = cohort['methods'][method]
            cells.append(f"{100*m['tv']:.2f}/{100*m['tv_prompt_upper95']:.2f}")
        tex.append(' & '.join(cells)+r'\\')
    tex.append(r"""\bottomrule
\end{tabular*}
\caption{Post hoc forecasts of dissent among two distinct reserved voters under full retention. Every eligible five-vote panel is kept. Cells report total variation in percentage points and the 95th percentile over 3,000 paired prompt resamples, fixing voters and fitted priors. Minimax projects the aggregate three-outcome estimate onto the simplex. Beta uses separate source prompts. Share and Panel draw two source votes with and without replacement, respectively. Winner predicts zero dissent. Wikimedia subgroups partition the first row. Reddit official validation reuses pairs from both folds. SummEval thresholds reuse prompts and compare crowds with experts. The final five rows condition on focal choices in Community Alignment. Neither MT-Bench pair has two reserved votes.}
\label{tab:full-panel}
\end{table*}""")
    return '\n'.join(tex)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['data','dpo','packets','wiki','out']:
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--table',type=Path)
    args = parser.parse_args()
    results = run(args.data,args.dpo,args.packets,args.wiki)
    args.out.write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
    if args.table:
        args.table.write_text(table(results))

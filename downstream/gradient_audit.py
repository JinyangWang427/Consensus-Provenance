"""Recover the fixed DPO gradient from estimated targets on the retained set."""
from pathlib import Path
import sys
import json
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study'))
from wiki_forecast import panels,J,K,FOLD,TWO

BOOTSTRAPS=3000


def groups(rows):
    _,idx,counts=np.unique([r['group'] for r in rows],return_inverse=True,return_counts=True)
    # Each column is an item. Average comparisons within the original prompt.
    return np.eye(len(counts))[:,idx]/counts[idx]


def beta_fit(hist):
    def objective(x):
        a=np.exp(x)
        return -hist@(betaln(np.arange(3)+a,5-np.arange(3)+a)-betaln(a,a))
    return float(np.exp(minimize_scalar(objective,method='bounded',bounds=(-9,10)).x))


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def audit_gradient(p,held,gram,agg,rho,a):
    acceptance=np.array([1.,1.,rho])
    law=p*acceptance[J]
    mass=law.sum(axis=1)
    correct=K/5.
    correct[2]=.4/rho
    correct[3]=1-.4/rho
    targets={'hard':(K>2).astype(float),'raw':K/5.,'corrected':correct,'fitted_beta':(K+a)/(5+2*a)}
    coef={name:law@(.5-w) for name,w in targets.items()}
    goal=mass*(.5-held[:,1]/held[:,0])
    # Exact consequence of averaging over the release draw at fixed item.
    np.testing.assert_allclose(coef['corrected'],p@(.5-K/5)+(1-rho)*.5*(p[:,3]-p[:,2]),atol=1e-13)
    rng=np.random.default_rng(987131)
    g=len(agg)
    draws=np.vstack([np.ones(g),rng.multinomial(g,np.ones(g)/g,size=BOOTSTRAPS)])
    def quadratic(G,coeff,only_point=False):
        if only_point:
            c=agg.mean(0)*coeff
            return c@G@c
        M=agg*coeff
        return np.sum((draws@(M@G@M.T))*draws,axis=1)/g**2
    byseed=[]
    for G in gram:
        truth=quadratic(G,goal)
        metrics={}
        for name,c in coef.items():
            error=quadratic(G,c-goal,only_point=name not in ('corrected','raw'))
            squared=error if np.ndim(error)==0 else error[0]
            estimated=quadratic(G,c,True)
            metrics[name]={'relative_l2':float(np.sqrt(squared/truth[0])),
                           'cosine':float((estimated+truth[0]-squared)/(2*np.sqrt(truth[0]*estimated))),
                           'norm_ratio':float(np.sqrt(estimated/truth[0]))}
            if name in ('corrected','raw'):
                metrics[name]['samples']=np.sqrt(error/truth)
        byseed.append(metrics)
    paired=np.mean([s['corrected'].pop('samples')-s['raw'].pop('samples') for s in byseed],axis=0)
    summary={k:{m:float(np.mean([r[k][m] for r in byseed])) for m in byseed[0][k]} for k in targets}
    return {'coverage':float(agg.mean(0)@mass),'correction_on_narrow_majority':float(correct[3]),
            'mean':summary,'by_seed':byseed,'corrected_minus_raw_l2':float(paired[0]),
            'paired_prompt_95':np.quantile(paired[1:],[.025,.975]).tolist()}


def twovotes(p,held,rows,G):
    eligible=held[:,0]>=2
    n,y=held[eligible].T
    x=n-y
    base=p[eligible]
    h=(base@FOLD)*TWO
    nb=(base[:,3:]@TWO[::-1])[:,None]
    na=(base[:,:3]@TWO)[:,None]
    hits=np.stack([y*(y-1),2*x*y,x*(x-1)],axis=1)/(n*(n-1))[:,None]
    observed=nb*hits+na*hits[:,::-1]
    agg=groups([r for r,ok in zip(rows,eligible) if ok])
    rng=np.random.default_rng(987132)
    draw=np.vstack([np.ones(len(agg)),rng.multinomial(len(agg),np.ones(len(agg))/len(agg),size=BOOTSTRAPS)])
    def compute(weights):
        mix=(draw@agg)*weights[None,:]
        d=mix@h.sum(axis=1)
        pred=(mix@h)/d[:,None]
        obs=(mix@observed)/d[:,None]
        tv=np.abs(pred-obs).sum(axis=1)*.5
        return {'predicted':pred[0].tolist(),'observed':obs[0].tolist(),'tv':float(tv[0]),
                'joint_label_error_and_noise_predicted':[float(pred[0,2]),float(pred[0,1]/2)],
                'joint_label_error_and_noise_observed':[float(obs[0,2]),float(obs[0,1]/2)],
                'component_error_95':np.quantile((pred-obs)[1:],[.025,.975],axis=0).T.tolist()}
    norm=G.diagonal(axis1=1,axis2=2)[:,eligible]
    return {'eligible_pairs':int(eligible.sum()),'prompts':len(agg),
            'unweighted':compute(np.ones(len(h))),
            'per_seed': [compute(w) for w in norm],
            'mean_squared_jacobian':compute(norm.mean(0))}


def run(args):
    source={r['item']:r['source'] for r in read(args.source) if r['dataset']=='Reddit' and r['mode']=='reserved'}
    rows=read(args.data/'test.jsonl')
    train=read(args.data/'train_17.jsonl')
    pool=json.loads((args.data/'held.json').read_text())
    held=np.array([pool[r['item']] for r in rows])
    with np.load(args.gram,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['items'],[r['item'] for r in rows])
        upper=saved['upper']
        meta=json.loads(str(saved['meta']))
    gram=np.zeros((len(upper),len(rows),len(rows)))
    i,j=np.triu_indices(len(rows))
    gram[:,i,j]=gram[:,j,i]=upper
    if np.min(np.linalg.eigvalsh(gram))<-.0001*gram.max():
        raise ValueError('Invalid Gram matrix')
    def law(group):
        return panels(*np.array([source[r['item']] for r in group]).T)
    fit=beta_fit(groups(train).mean(axis=0)@law(train)@FOLD)
    p=law(rows)
    agg=groups(rows)
    out={'scope':'Pre-optimization DPO at the fixed reference. Report ratios and cosine against the '
                 'reserved-vote mean gradient of the same selected population. Results use aggregated '
                 'panels and release coins. Intervals resample prompts with fixed pools. The two-person '
                 'errors divide squared deviations by mean squared Jacobian norm over the same release.',
         'meta':meta,'beta_prior':fit,'replicates':BOOTSTRAPS,
         'one':{str(r):audit_gradient(p,held,gram,agg,r,fit) for r in (1.,.8,.4,.2)},
         'two':twovotes(p,held,rows,gram)}
    check=json.loads(args.transfer.read_text())['cohorts']['Reddit/official/validation']
    np.testing.assert_allclose(check['observed'],out['two']['unweighted']['observed'],rtol=0,atol=1e-12)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/dpo'))
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--gram',type=Path,required=True)
    parser.add_argument('--transfer',type=Path,default=Path('results/panel_transfer.json'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=run(args)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for r,v in result['one'].items():
        print(r,{k:round(x['relative_l2'],4) for k,x in v['mean'].items()},v['paired_prompt_95'])
    print(result['two']['mean_squared_jacobian'])

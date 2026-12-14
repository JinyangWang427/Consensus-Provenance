"""Question composition sensitivity. The randomization error within a fixed panel is exact."""
import argparse
import json
import numpy as np
from . import fresh_qa as qa, forecast as f, price_transfer as pt, data

R,SEED,BATCH=10000,819270,100
RULES=('combined','veto4')
MODELS=('extra','extra_smol')

def summary(x):
    return dict(full=float(x[0]),percentiles=np.percentile(x[1:],[2.5,50,97.5]).tolist())

def main(write):
    out=dict(draws=R,seed=SEED,batch=BATCH,scope='Exploratory paired question bootstrap, fixed models and tasks.',
             inputs={},tasks={},pooled={})
    panels={}
    for stem in MODELS:
        src=qa.OUT/(stem+'_votes.json')
        panels[stem]=json.loads(src.read_text())['tasks']
        out['inputs'][stem]=data.digest(src)
    rng=np.random.default_rng(SEED)
    all_cells={k:[] for k in RULES}
    for task in f.TASKS:
        cells=out['tasks'][task]={}
        ids=[i for i,_ in panels[MODELS[0]][task]]
        # Draw independent question indices within each task, paired across models and rules.
        weights=np.zeros((1+R,f.N),dtype=np.uint16)
        weights[0]=1
        for j in range(1,R+1,BATCH):
            sample=rng.integers(0,f.N,size=(BATCH,f.N))
            for a,row in enumerate(sample):
                weights[j+a]=np.bincount(row,minlength=f.N)
        for stem in MODELS:
            bank=panels[stem][task]
            assert [i for i,_ in bank]==ids
            d=pt.extract(*f.arrays(bank))
            ref=json.loads((qa.OUT/(stem+'.json')).read_text())['tasks'][task]['strict']['methods']
            cells[stem]={}
            for k in RULES:
                j=d.names.index(k)
                b=d.b[:,j]
                q=1-d.e[:,j]
                assert np.all((q>0)|(b==0))
                extra=np.divide(b*b,q,where=q>0,out=np.zeros_like(q))
                v=d.R[:,j]
                a=weights@np.stack((b,v-b*b,v+extra,d.c[:,j],d.t),axis=1)
                raw=(a[:,0]**2+a[:,1])*1e4/f.N**2
                adj=a[:,2]*1e4/f.N**2
                savings=(1-a[:,3]/a[:,4])*100
                reduction=np.sqrt(np.maximum(raw,0))-np.sqrt(np.maximum(adj,0))
                for l,x in ((k,adj),(k+'_raw',raw)):
                    assert abs(x[0]-ref[l]['rmse_pp']**2)<1e-10
                    assert abs(savings[0]-ref[l]['saving_pct'])<1e-9
                cells[stem][k]=dict(raw_minus_adjusted_rmse_pp=summary(reduction),
                                   saving_pct=summary(savings))
                all_cells[k].append((raw,adj,savings))
    for k,rows in all_cells.items():
        raw,adj,saved=np.mean(np.array(rows),axis=0)
        out['pooled'][k]=dict(raw_minus_adjusted_rmse_pp=summary(np.sqrt(raw)-np.sqrt(adj)),
                              saving_pct=summary(saved))
        print(k,out['pooled'][k])
    path=qa.OUT/'qa_resample.json'
    if write:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    else:
        qa.check(out,json.loads(path.read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    main(p.parse_args().write)

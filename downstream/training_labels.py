"""Post-training audit of the actual optimization batches. Never used by train.py."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from crosscheck import candidates


def audit(data, votes, trace):
    logs=json.loads(trace.read_text())
    held=json.loads(votes.read_text())
    runs=logs['final']['runs']
    seeds=sorted({r['seed'] for r in runs})
    arms=sorted({r['arm'] for r in runs})
    rosters={s:list(map(json.loads,(data/f'train_{s}.jsonl').read_text().splitlines())) for s in seeds}
    groups=sorted({r['group'] for r in rosters[seeds[0]]})
    gi={g:i for i,g in enumerate(groups)}
    mass={name:np.zeros((len(groups),len(seeds),len(arms),2))
          for name in ('unique_pairs','actual_draws','prompt_weighted_before_filter')}
    batch_hashes={(r['arm'],r['seed']):r['ordered_draws_sha256'] for r in runs}
    for r in logs['deep']['runs']:
        if batch_hashes[r['arm'],r['seed']]!=r['ordered_draws_sha256']:
            raise ValueError('Changed training order in all-layer check')
    for i,s in enumerate(seeds):
        rows=rosters[s]
        sizes=Counter(r['group'] for r in rows)
        for j,arm in enumerate(arms):
            keep=candidates(rows,s,arm)
            rng=random.Random(382094+s)
            draws=[]
            while len(draws)<1088:
                order=list(range(len(rows)))
                rng.shuffle(order)
                draws.extend(k for k in order if k in keep)
            draws=draws[:1088]
            ids=[rows[k]['item'] for k in draws]
            if hashlib.sha256(json.dumps(ids).encode()).hexdigest()!=batch_hashes[arm,s]:
                raise ValueError('Draw manifest mismatch')
            for k,count in Counter(draws).items():
                row=rows[k]
                total,yes=held[row['item']]
                support=(yes if row['k']>2 else total-yes)/total
                g=row['group']
                for name,w in [('unique_pairs',1.),('actual_draws',count),
                               ('prompt_weighted_before_filter',1/sizes[g])]:
                    mass[name][gi[g],i,j]+=np.array([support,1.])*w
    resamples=np.random.default_rng(411301).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=3000)
    out={'scope':'Post hoc. Archived reserved votes on training items were accessed after training. '
                 'This score grades each sampled five-person majority. Soft has the same underlying majority '
                 'as full but trains on all five votes. Intervals resample original training prompts and '
                 'hold fitted seeds, source panels and worker pools fixed. No test outcomes enter these estimates.',
         'seeds':seeds,'prompts':len(groups),'replicates':len(resamples)}
    for name,cube in mass.items():
        def ratio(m):
            return m[...,0]/m[...,1]
        point=ratio(cube.sum(axis=0))
        boot=ratio((resamples@cube.reshape(len(groups),-1)).reshape(-1,len(seeds),len(arms),2))
        sub={'arms':{a:{'support':float(point[:,j].mean()),'by_seed':point[:,j].tolist()}
                      for j,a in enumerate(arms)},'differences':{}}
        for a,b in [('symmetric','random'),('symmetric','full'),('wide','symmetric'),
                    ('sky','match_sky'),('qwen','match_qwen')]:
            x,y=arms.index(a),arms.index(b)
            vals=point[:,x]-point[:,y]
            dist=(boot[:,:,x]-boot[:,:,y]).mean(axis=1)
            sub['differences'][a+'_minus_'+b]={'estimate':float(vals.mean()),'by_seed':vals.tolist(),
                                              'prompt_95':np.quantile(dist,[.025,.975]).tolist()}
        out[name]=sub
        print(name,sub['differences']['symmetric_minus_random'])
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--votes',type=Path,required=True)
    p.add_argument('--trace',type=Path,default=Path('results/dpo_traces.json'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.data,a.votes,a.trace),indent=2,allow_nan=False)+'\n')

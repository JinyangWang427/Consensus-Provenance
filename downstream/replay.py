"""Freeze the per-answer log probabilities or replay all DPO comparisons on CPU.

No question, response, vote, or worker identifier is stored in the score archive.
The supplied test item hashes must match the order of the original run.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate import score_runs


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        yield from map(json.loads,f)


def freeze(pred_dir, data, path, tokenizer):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer))
    test=list(lines(data/'test.jsonl'))
    items=[r['item'] for r in test]
    scores={'items':np.array(items), 'lengths':np.array([
            [len(tok.encode(r[k],add_special_tokens=False).ids)+1 for k in ('a','b')]
            for r in test],dtype=np.int32)}
    if len(set(items))!=len(test):
        raise ValueError('Repeated test keys')
    for file in sorted(pred_dir.glob('*.pred.jsonl')):
        rows=list(lines(file))
        if [r['item'] for r in rows]!=items:
            raise ValueError('Test order has changed')
        tag=f"{rows[0]['arm']}_{rows[0]['seed']}"
        if file.name!=tag+'.pred.jsonl':
            raise ValueError('Unexpected prediction path')
        for group,keys in ((tag,('a_logp','b_logp')),('reference',('a_ref','b_ref'))):
            vals=np.array([[r[k] for k in keys] for r in rows])
            if group in scores:
                np.testing.assert_array_equal(scores[group],vals)
            scores[group]=vals.astype(np.float32)
            np.testing.assert_array_equal(scores[group], vals)
    np.savez_compressed(path,**scores)


def point(x):
    return x['estimate']


def diagnostics(rows,held,splits,archive,ref):
    lengths=archive['lengths']
    groups=np.array([r['group'] for r in rows])
    targets=np.array([held[r['item']][1]/held[r['item']][0] for r in rows])
    tags=sorted(set(archive.files)-{'items','lengths','reference'})
    out={}
    for split in ['all',*sorted(set(splits.values()))]:
        mask=np.array([split=='all' or splits[r['item']]==split for r in rows])
        _,idx,count=np.unique(groups[mask],return_inverse=True,return_counts=True)
        weight=1/count[idx]/len(count)
        def mean(x):
            return float(weight @ x[mask])
        def dec(margin):
            return (np.sign(margin)+1)/2
        def stats(margin):
            c=dec(margin)
            shorter=dec(lengths[:,0]-lengths[:,1])
            return {'support':mean(c*targets+(1-c)*(1-targets)),
                    'picks_shorter_on_unequal':mean(((c*shorter+(1-c)*(1-shorter))*(shorter!=.5)))/mean(shorter!=.5)}
        def diff(x):
            return x[:,1]-x[:,0]
        part={'prompts':len(count),'longer_baseline':stats(diff(lengths))['support'],
              'shorter_baseline':stats(-diff(lengths))['support'],
              'base_sum':stats(diff(ref)), 'base_per_token':stats(diff(ref/lengths))}
        for arm in sorted({tag.rsplit('_',1)[0] for tag in tags}):
            records=[archive[t].astype(float) for t in tags if t.rsplit('_',1)[0]==arm]
            part[arm]={}
            for name,calc in {'policy_sum':lambda x:x,'policy_per_token':lambda x:x/lengths,
                              'implicit_sum':lambda x:x-ref,
                              'implicit_per_token':lambda x:(x-ref)/lengths}.items():
                runs=[stats(diff(calc(x))) for x in records]
                part[arm][name]={k:float(np.mean([v[k] for v in runs])) for k in runs[0]}
        out[split]=part
    return out


def replay(data,path,result):
    rows=list(lines(data/'test.jsonl'))
    held=read(data/'held.json')
    splits=read(data/'test_splits.json')
    original=read(result)
    if hashlib.sha256((data/'held.json').read_bytes()).hexdigest()!=original['inputs']['held_sha256']:
        raise ValueError('Held vote digest differs')
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['items'],[r['item'] for r in rows])
        ref=archive['reference'].astype(float)
        def predictions():
            for tag in sorted(set(archive.files)-{'items','lengths','reference'}):
                arm,seed=tag.rsplit('_',1)
                for row,(a,b),(ar,br) in zip(rows,archive[tag].astype(float),ref,strict=True):
                    yield dict(item=row['item'],group=row['group'],arm=arm,seed=int(seed),
                               policy=float(b-a),reference=float(br-ar))
        report=score_runs(predictions(),held,splits=splits)
        for key in ('test','mean','by_seed','by_split'):
            if original[key]!=report[key]:
                raise ValueError(f'Failed CPU replay of {key} from {path}')
        analysis=diagnostics(rows,held,splits,archive,ref)
        for key,part in analysis.items():
            primary=(report if key=='all' else report['by_split'][key])['mean']
            for metric in ('implicit','policy'):
                for arm,rec in primary[metric]['arms'].items():
                    value=part['base_sum'] if arm=='base' else part[arm][metric+'_sum']
                    np.testing.assert_allclose(value['support'],point(rec['support']),rtol=0,atol=1e-12)
    print('Reproduced all pooled, seed and split estimates and prompt intervals from',path)
    return analysis


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/dpo'))
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--names',nargs='+',choices=['main','extra','deep'],default=['main','extra','deep'])
    p.add_argument('--freeze',action='store_true',help='Pack new scores from the specified completed local training runs')
    args=p.parse_args()
    for name in args.names:
        data=args.data/'extra' if name=='extra' else args.data
        pred=args.data/('deep' if name=='deep' else 'final')/('extra' if name=='extra' else 'main')
        path=args.results/('dpo_'+name+'_scores.npz')
        if args.freeze:
            freeze(pred,data,path,args.data/'model/tokenizer.json')
        check=replay(data,path,args.results/('dpo_'+name+'.json'))
        if args.freeze:
            out=args.results/('dpo_'+name+'_length.json')
            out.write_text(json.dumps(check,allow_nan=False,indent=2)+'\n')

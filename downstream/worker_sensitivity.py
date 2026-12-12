"""Independent prompt and reserved-worker sensitivity for frozen pair rankings.

OPENBLAS_NUM_THREADS=1 python downstream/worker_sensitivity.py --public data/public
OPENBLAS_NUM_THREADS=1 python downstream/worker_sensitivity.py --public data/public \
    --run data/dpo/deep --main results/dpo_deep.json --main-only --out data/dpo/deep/workers.json
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = [('symmetric','random'), ('symmetric','full'), ('sky','match_sky'), ('soft','full')]
REPLICATES = 3000
SEED = 539711


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_ballots(public, files):
    """Match exact rendered prompt and two texts independently of item-key construction."""
    path = public/'reddit-validation.parquet'
    if sha(path) != json.loads((ROOT/'study/inputs.json').read_text())[path.name]['sha256']:
        raise ValueError('Unexpected validation shard')
    lookup, groups, partitions = {}, {}, {}
    for data in files:
        splits = json.loads((data/'test_splits.json').read_text())
        for row in map(json.loads,(data/'test.jsonl').read_text().splitlines()):
            key = row['prompt'],row['a'],row['b']
            item = row['item']
            if key in lookup or item in groups or row['a']>=row['b']:
                raise ValueError('Duplicate or noncanonical comparison')
            lookup[key] = item
            groups[item] = row['group']
            partitions[item] = splits[item]
    votes = defaultdict(lambda:defaultdict(set))
    cols = ['info','summaries','worker','choice','split']
    for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=3000):
        for row in batch.to_pylist():
            w = row['worker']
            if not w or row['choice'] not in (0,1) or len(row['summaries'])!=2:
                continue
            token = hashlib.sha256(('reserved-worker:'+str(w)).encode()).digest()
            if int.from_bytes(token[:8],'big') % 3:
                continue
            info = row['info']
            if info['post']:
                title = info['title']+'\n\n' if info.get('title') else ''
                question = 'Summarize the following Reddit post.\n\n'+title+info['post']
            elif info['article']:
                question = 'Summarize the following news article.\n\n'+info['article']
            else:
                continue
            pair = [s['text'] for s in row['summaries']]
            item = lookup.get((question,*sorted(pair)))
            if item is None:
                continue
            which = partitions[item]
            if row['split']!=('valid2' if which in ('reddit_extra','cnn_dm') else which):
                raise ValueError('Official split mismatch')
            votes[item][w].add(int(pair[row['choice']]==max(pair)))
    if votes.keys() != groups.keys():
        raise ValueError('Missing raw ballot join')
    return groups, {i:{w:next(iter(a)) for w,a in v.items() if len(a)==1} for i,v in votes.items()}


def predictions(pred_dir, report, groups, items):
    """Check frozen inputs before computing choices from the individual A/B log scores."""
    scores, references = {}, {}
    for name,digest in report['inputs']['predictions_sha256'].items():
        path = pred_dir/name
        if sha(path)!=digest:
            raise ValueError(f'Changed predictions in {path}')
        for row in map(json.loads,path.read_text().splitlines()):
            arm, seed, key = row['arm'], str(row['seed']), row['item']
            if groups[key]!=row['group'] or (arm,seed,key) in scores:
                raise ValueError('Unexpected group or duplicate prediction')
            p = row['b_logp']-row['a_logp']
            ref = row['b_ref']-row['a_ref']
            if (p!=row['policy'] or ref!=row['reference'] or
                    references.setdefault((seed,key),ref)!=ref or not np.isfinite([p,ref]).all()):
                raise ValueError('Inconsistent scores')
            scores[arm,seed,key] = (p,p-ref)
    seeds = sorted(report['test']['seeds'])
    arms = set(report['mean']['implicit']['arms'])
    # Average decisions per seed first. Sign of an average score is a different target.
    names, cols = [], []
    for a,b in CONTRASTS:
        if not {a,b} <= arms:
            continue
        names.append(a+'_minus_'+b)
        def signed(arm):
            return np.sign([[scores[arm,s,i] for s in seeds] for i in items])
        cols.append((signed(a)-signed(b))*.5)
    if not cols:
        raise ValueError('No requested contrasts found')
    return names, np.stack(cols,axis=-1)


def sensitivity(ids, groups, votes, differences, names, report):
    """A draw samples an exponential weight per worker and a second per prompt.

    Normalize workers within a comparison and average uniformly over the
    comparisons for each prompt. Apply identical draws to both arms and all seeds.
    """
    workers = sorted({w for key in ids for w in votes[key]})
    wid = {w:j for j,w in enumerate(workers)}
    prompts, g, sizes = np.unique([groups[i] for i in ids],return_inverse=True,return_counts=True)
    entries = [(i,wid[w],2*b-1) for i,key in enumerate(ids) for w,b in votes[key].items()]
    ii,jj,signs = zip(*entries)
    shape = (len(ids),len(workers))
    label = csr_matrix((signs,(ii,jj)),shape=shape)
    count = csr_matrix((np.ones(len(ii)),(ii,jj)),shape=shape)
    if [len(ids),len(prompts),len(entries)] != [report['test'][k] for k in ('pairs','prompts','reserved_votes')]:
        raise ValueError('Cohort sizes differ from the scoring report')
    worker_count = np.asarray(count.sum(axis=1)).ravel()
    if not np.all(worker_count>0):
        raise ValueError('No reserved worker')
    # For a choice probability z and B probability p, support is 1-p+z(2p-1).
    # The common first term cancels in the difference, leaving only z_A-z_B.
    unweighted = np.asarray(label.sum(axis=1)).ravel()/worker_count
    def scores(ww,pw):
        signed = (label@ww)/(count@ww)
        weighted = (pw/pw.sum(axis=0))[g]*signed/sizes[g,None]
        return weighted.T @ differences.mean(axis=1).reshape(len(ids),-1)
    point = scores(np.ones((len(workers),1)),np.ones((len(prompts),1))).reshape(2,-1)
    by_seed = np.einsum('i,iskt->skt',unweighted/sizes[g]/len(prompts),differences)
    rng = np.random.default_rng(SEED)
    draws = np.vstack([scores(rng.exponential(size=(len(workers),100)),
                              rng.exponential(size=(len(prompts),100))) for _ in range(REPLICATES//100)])
    intervals = np.quantile(draws,[.025,.975],axis=0).reshape(2,2,-1)
    result = {'pairs':len(ids),'prompts':len(prompts),'workers':len(workers),'ballots':len(entries),
              'single_vote_pairs':int((worker_count==1).sum()),
              'pairs_with_disagreeing_reserved_workers':int((abs(unweighted)<1).sum())}
    for k,mode in enumerate(('policy','implicit')):
        result[mode] = {}
        for j,name in enumerate(names):
            def target(row):
                return row[mode]['contrasts'][name]['support']['estimate']
            np.testing.assert_allclose(point[k,j],target(report['mean']),rtol=0,atol=1e-12)
            for s,seed in enumerate(sorted(report['test']['seeds'])):
                np.testing.assert_allclose(by_seed[s,k,j],target(report['by_seed'][seed]),rtol=0,atol=1e-12)
            result[mode][name] = {'estimate':float(point[k,j]),'crossed_95':intervals[:,k,j].tolist()}
    return result


def check_cohort(data, pred_dir, report_path, groups, votes):
    report = json.loads(report_path.read_text())
    held = json.loads((data/'held.json').read_text())
    splits = json.loads((data/'test_splits.json').read_text())
    for file,tag in [('held.json','held_sha256'),('test_splits.json','splits_sha256')]:
        if tag in report['inputs'] and sha(data/file)!=report['inputs'][tag]:
            raise ValueError('Changed evaluation file')
    items = sorted(held)
    for key in items:
        if [len(votes[key]),sum(votes[key].values())]!=held[key]:
            raise ValueError('Reconstructed votes differ from archived counts')
    names, diff = predictions(pred_dir,report,groups,items)
    result = sensitivity(items,groups,votes,diff,names,report)
    result.update(seeds=report['test']['seeds'],report_sha256=sha(report_path))
    if 'by_split' in report:
        result['by_split'] = {}
        for name,sub in sorted(report['by_split'].items()):
            sel = [i for i,key in enumerate(items) if splits[key]==name]
            result['by_split'][name] = sensitivity([items[i] for i in sel],groups,votes,diff[sel],names,sub)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('data/dpo'))
    parser.add_argument('--run',type=Path,default=Path('data/dpo/final'))
    parser.add_argument('--main',type=Path,default=Path('results/dpo_main.json'))
    parser.add_argument('--extra',type=Path,default=Path('results/dpo_extra.json'))
    parser.add_argument('--main-only',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('results/dpo_workers.json'))
    a = parser.parse_args()
    specs = [('main',a.data,a.main)]
    if not a.main_only:
        specs.append(('extra',a.data/'extra',a.extra))
    groups, votes = raw_ballots(a.public,[data for _,data,_ in specs])
    result = {'scope':'Support differences in probability units. Each value averages trained-seed decisions, then pairs within prompts, then prompts. '
                       'Paired exponential reweighting of prompts and reserved workers, holding the fitted runs fixed. Worker weights are normalized within each item. '
                       'Reweighting does not change a single-vote or unanimous panel. These sensitivity ranges cannot establish generalization to new workers.',
              'checks':'Every raw held count and every included seed and pooled point contrast matched the frozen reports.',
              'replicates':REPLICATES,'seed':SEED}
    for name,data,report in specs:
        result[name] = check_cohort(data,a.run/name,report,groups,votes)
        print(name,result[name]['pairs'],result[name]['workers'],result[name]['pairs_with_disagreeing_reserved_workers'])
        for mode in ('implicit','policy'):
            for key,d in result[name][mode].items():
                print(mode,key,'%.3f [%.3f, %.3f] pp'%tuple(100*x for x in [d['estimate'],*d['crossed_95']]))
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

"""Split immutable public ballots into source-side summaries and sealed audit counts."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'confirmation'))
from disclosure_examples import coval_examples
from panel_size import split_hash
from infinity import read_data
from score_judge import digest


def check_inputs(directory):
    for name, info in json.loads((ROOT/'study'/'inputs.json').read_text()).items():
        path = directory/name
        if not path.is_file():
            directory.mkdir(exist_ok=True, parents=True)
            with urlopen(info['url'], timeout=180) as stream:
                payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != info['sha256']:
                raise ValueError(f'Download mismatch: {name}')
            path.write_bytes(payload)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != info['sha256']:
                raise ValueError(f'Input digest mismatch: {name}')


def group(domain, prompt):
    return digest(domain+'\0'+prompt)


def add(ledger, key, person, vote):
    if person is None or not str(person).strip():
        return
    box = ledger.setdefault(key, {})
    person = str(person)
    if person not in box:
        box[person] = vote
    elif box[person] != vote:
        box[person] = None


def pair_record(ledger, dataset, prompt, first, second, worker, choice):
    if first==second or choice not in (0,1):
        return
    ordered=sorted([first,second])
    winner=(first,second)[choice]
    prompt_id=group(dataset,prompt)
    key=(dataset,prompt_id,digest('\0'.join([prompt_id,*ordered])))
    add(ledger,key,worker,int(winner==ordered[1]))


def binary_benchmarks(directory):
    ledger={}
    for name in ['reddit-train','reddit-validation']:
        for batch in pq.ParquetFile(directory/(name+'.parquet')).iter_batches(batch_size=3000):
            for row in batch.to_pylist():
                info=row['info']
                if info['post']:
                    source='Reddit'; prompt=json.dumps([info.get('subreddit'),info.get('title'),info['post']],ensure_ascii=False)
                elif info['article']:
                    source='CNN-DM';prompt=info['article']
                else:
                    continue
                texts=[s['text'] for s in row['summaries']]
                if len(texts)==2:pair_record(ledger,source,prompt,*texts,row['worker'],row['choice'])
    for r in pq.read_table(directory/'prolific.parquet').to_pylist():
        preference={'A':0,'B':1,'tie':None}[r['choice_canonical']]
        pair_record(ledger,'Prolific',r['prompt'],r['response_a'],r['response_b'],r['participant_id'],preference)
    for r in pq.read_table(directory/'mt.parquet').to_pylist():
        turn=r['turn']
        candidates=[r[key][:2*turn] for key in ['conversation_a','conversation_b']]
        # Group all rounds and competing answers to a single original question.
        texts=[json.dumps(v,sort_keys=True,ensure_ascii=False) for v in candidates]
        choice={'model_a':0,'model_b':1,'tie':None,'tie (bothbad)':None}[r['winner']]
        pair_record(ledger,'MT-Bench',str(r['question_id']),*texts,r['judge'],choice)
    for name in ['350','990']:
        with (directory/('dices-'+name+'.csv')).open() as f:
            for r in csv.DictReader(f):
                choice=r['Q_overall'].strip().lower()
                if choice not in ('yes','no'):
                    continue
                dataset='DICES-'+name
                g=group(dataset,r['item_id'])
                add(ledger,(dataset,g,g),r['rater_id'],int(choice=='yes'))
    for r in coval_examples(directory/'coval.jsonl'):
        ledger['CoVal',r['group'],r['id']]={w:int(v>0) for w,v in r['raters'].items()}
    for (dataset,g,k),records in ledger.items():
        votes={w:v for w,v in records.items() if v is not None}
        if len(votes)<4:
            continue
        yield dataset,g,k,votes


def two_counts(votes):
    v=list(votes)
    return [len(v),sum(v)]


def prepare(directory, source_path, audit_path, independent_path=None):
    sources=[]; audited={}
    def save(dataset,g,k,mode,src,held):
        if not src or (held is not None and not held):
            return
        uid=digest(dataset+'\0'+mode+'\0'+k)
        sources.append(dict(dataset=dataset,group=g,item=uid,mode=mode,source=two_counts(src)))
        if held is not None:
            audited[uid]=two_counts(held)
    for dataset,g,k,vs in binary_benchmarks(directory):
        save(dataset,g,k,'all',list(vs.values()),None)
        a=[]; b=[]
        for w,v in vs.items():
            (b if split_hash('reserved-worker:'+w)%3==0 else a).append(v)
        save(dataset,g,k,'reserved',a,b)
        if dataset=='MT-Bench':
            save(dataset,g,k,'expert-to-author',[v for w,v in vs.items() if w.startswith('expert_')],
                 [v for w,v in vs.items() if w.startswith('author_')])
    for r in read_data(directory/'infinity.parquet'):
        g=digest(r['user_query']);k=digest('\0'.join([g,r['response_1'],r['response_2']]))
        save('INFINITY',g,k,'all',[int(v<0) for v in r['human_labels'] if v],None)
    with (directory/'summeval.jsonl').open() as f:
        for line in f:
            r=json.loads(line); g=group('SummEval',r['id']); k=digest(g+'\0'+r['model_id'])
            for threshold in (3,4,5):
                save('SummEval-'+str(threshold),g,k,'crowd-to-expert',
                     [int(v['relevance']>=threshold) for v in r['turker_annotations']],
                     [int(v['relevance']>=threshold) for v in r['expert_annotations']])
    ids=[r['item'] for r in sources]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate item within design')
    for p in (source_path,audit_path):p.parent.mkdir(parents=True,exist_ok=True)
    source_path.write_text(''.join(json.dumps(r)+'\n' for r in sorted(sources,key=lambda r:r['item'])))
    audit_path.write_text(json.dumps(audited,sort_keys=True))
    if independent_path is not None:
        independent_path.parent.mkdir(parents=True,exist_ok=True)
        independent_path.write_text(''.join(json.dumps(r)+'\n' for r in sorted(sources,key=lambda r:r['item']) if r['mode']!='all'))
    print('Available groups',dict(sorted(Counter(r['dataset'] for r in sources if r['mode']=='all').items())))
    print('Source and external ballots were written to separate files.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','source','audit']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--independent-source',type=Path)
    a=p.parse_args()
    check_inputs(a.data)
    prepare(a.data,a.source,a.audit,a.independent_source)

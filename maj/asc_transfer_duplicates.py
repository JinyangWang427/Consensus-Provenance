"""Remove both sides of shared source files, then all duplicate trace vectors.

Run after asc_transfer. Reconstruct panels directly from original ASC data.
"""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile

from . import asc_transfer as at
from . import asc_data


def run(args):
    archive=asc_data.get(args,'asc/outputs.zip',asc_data.URL,asc_data.SHA,limit=71840143)
    parse=asc_data.singleton_grader(args)
    plan=at.ROOT/'maj/asc_transfer_addendum.md'
    main=at.BASE/'asc_transfer.json'
    files=defaultdict(list)
    inventory={}
    observations=defaultdict(lambda:defaultdict(list))
    seen=defaultdict(Counter)
    with ZipFile(archive) as z:
        for name in sorted(m.filename for m in z.infolist() if not m.is_dir()):
            model,task,seed=asc_data.MEMBER.fullmatch(name).groups()
            slug=asc_data.MODELS[model]
            strings=task not in ('gsm','asdiv','svamp')
            content=z.read(name)
            key=(slug,task,int(seed))
            checksum=sha256(content).hexdigest()
            files[checksum].append(key)
            inventory[key]=checksum
            for line in content.splitlines():
                rec=json.loads(line)
                if len(rec['answers'])<32:
                    continue
                uid=asc_data.cluster_id(rec,task)
                for w,(start,end) in at.WINDOWS.items():
                    if len(rec['answers'])<end:
                        continue
                    traces=rec['generation'][start:end]
                    text=json.dumps(traces,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
                    identity=(uid,sha256(text).digest())
                    seen[w][identity]+=1
                    # Re-label each window separately, in descending reverse order.
                    marks={}
                    rows=[]
                    for answer in reversed(rec['answers'][start:end]):
                        tag,grade=parse(answer,rec['target'],strings)
                        token=-1 if tag is None else marks.setdefault(tag,len(marks))
                        rows.append((token,int(grade)))
                    profile=at.profiles(*at.signature(rows))
                    observations[w][key].append((identity,profile))
    assert len(inventory)==76
    reference=json.loads(main.read_bytes())
    out=dict(addendum_sha256=at.digest(plan),original_sha256=at.digest(main),
             shared_files={k:v for k,v in files.items() if len(v)>1},
             archive_sha256=asc_data.SHA,windows={})
    assert len(out['shared_files'])==3
    for w,bank in observations.items():
        start,end=at.WINDOWS[w]
        K=end-start
        old={(x['model'],x['task'],x['seed']):x for x in reference['conditions'][w]}
        assert set(bank)==set(old)
        results=out['windows'][w]=dict(
            repeated_trace_groups=sum(n>1 for n in seen[w].values()),
            repeated_trace_rows=sum(n for n in seen[w].values() if n>1))
        for setting in ('all','no_shared_files','no_repeated_traces'):
            cells=[]
            dropped=Counter()
            for key,group in bank.items():
                slug,task,seed=key
                if setting!='all' and len(files[inventory[key]])>1:
                    dropped['shared_files']+=1
                    dropped['rows_in_shared_files']+=len(group)
                    continue
                selected=[p for i,p in group if setting!='no_repeated_traces' or seen[w][i]==1]
                dropped['remaining_repeated_rows']+=len(group)-len(selected)
                if not selected:
                    dropped['empty_files']+=1
                    continue
                row=dict(model=slug,task=task,seed=seed,n=len(selected),methods={})
                for name in at.METHODS:
                    m=at.metric([p[name] for _,p in selected],K)
                    row['methods'][name]={k:m[k] for k in ('rmse_pp','saving_pct','bias_pp')}
                    if setting=='all':
                        assert abs(at.mean(y for y,p in selected)*100-old[key]['target_pct'])<1.e-12
                        for k,v in row['methods'][name].items():
                            assert abs(v-old[key]['methods'][name][k])<1.e-12
                cells.append(row)
            if setting=='all':
                assert at.summarize(cells)==reference['summaries'][w]['overall']
                continue
            results[setting]=dict(removed=dict(dropped),summary=at.summary(cells),cells=cells)
            print(w,setting,dropped,results[setting]['summary']['overall'],flush=True)
    args.dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--data',type=Path,default=asc_data.OUT)
    p.add_argument('--dest',type=Path,default=at.BASE/'asc_transfer_duplicates.json')
    a=p.parse_args()
    run(SimpleNamespace(out=a.data,cache=a.cache,offline=a.offline,dest=a.dest))

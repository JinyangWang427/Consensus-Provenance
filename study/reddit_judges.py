"""Score two public text judges on the locked Reddit disjoint-worker test pairs."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time
import pyarrow.parquet as pq
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'confirmation'))
from prepare import group, check_inputs
from score_judge import score,digest
from score_specialist import reward_scores


def examples(data,source,fold=1):
    keys={}
    for l in source.read_text().splitlines():
        r=json.loads(l)
        if r['dataset']=='Reddit' and r['mode']=='reserved' and int(r['group'][:16],16)%2==fold and r['source'][0]>=5:keys[r['item']]=r['group']
    rows={}
    for name in ['reddit-train','reddit-validation']:
        for batch in pq.ParquetFile(data/(name+'.parquet')).iter_batches(columns=['info','summaries'],batch_size=3000):
            for r in batch.to_pylist():
                i=r['info']
                if not i['post']:continue
                g=group('Reddit',json.dumps([i.get('subreddit'),i.get('title'),i['post']],ensure_ascii=False))
                pair=sorted(t['text'] for t in r['summaries'])
                k=digest('Reddit\0reserved\0'+digest('\0'.join([g,*pair])))
                if k not in keys or k in rows:continue
                post=(i['title']+'\n\n' if i.get('title') else '')+i['post']
                rows[k]=dict(id=k,group=g,prompt='Summarize the following Reddit post.\n\n'+post,response_1=pair[0],response_2=pair[1])
    if set(keys)!=set(rows):raise ValueError('Text pairs do not align to sealed items')
    return [rows[k] for k in sorted(rows)]


def inference(rows,args):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    t=time.monotonic()
    if args.judge=='qwen':
        result=score(rows,args.qwen,'qwen')
    else:
        qt=AutoTokenizer.from_pretrained(args.qwen,local_files_only=True)
        tok=AutoTokenizer.from_pretrained(args.reward,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(args.reward,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model.config.pad_token_id=tok.pad_token_id
        tok.padding_side='right'
        result=reward_scores(rows,model,tok,qt)
    with gzip.open(args.out,'xt') as f:
        for k,v in sorted(result.items()):f.write(json.dumps({'item':k,'margin':v})+'\n')
    print(json.dumps({'model':args.judge,'eligible':len(rows),'scored':len(result),'seconds':time.monotonic()-t,'peak_torch_GiB':torch.cuda.max_memory_allocated()/2**30}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data','source','qwen','reward','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--judge',choices=['qwen','sky'],required=True)
    p.add_argument('--fold',type=int,choices=(0,1),default=1)
    args=p.parse_args();check_inputs(args.data)
    inference(examples(args.data,args.source,args.fold),args)

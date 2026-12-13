"""Score paid token streams, separating EOS, truncation and answer extraction."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .check_open import METHODS
from .gpu_watch import BASE,write
from .gsm_data import parse
from .live_pilot import setup
from .open_baseline import Engine

PARSERS=('flexible','explicit','finished')


def event(tok, ids, eos, gold):
    text=tok.decode(ids,skip_special_tokens=True)
    number,channel=parse(text)
    return dict(tokens=len(ids),eos=ids[-1] in eos,channel=channel,
                value=number,grade=int(number==gold))


def encode(item,groups,parser):
    if parser not in PARSERS:
        raise ValueError(parser)
    key=item['value']
    if parser!='flexible' and item['channel'] not in ('box','marker'):
        key=None
    if parser=='finished' and not item['eos']:
        key=None
    if key is None:
        return -1,0,item['tokens']
    return groups.setdefault(key,len(groups)),item['grade'],item['tokens']


def summary(engine,tok,slots,eos,gold,cap):
    events=[event(tok,ids[:cap],eos,gold) for ids in slots]
    assert len(events)==32
    panel=dict(cap=cap,tokens=sum(v['tokens'] for v in events),
               unfinished=sum(not v['eos'] for v in events),
               channels=dict(Counter(v['channel'] for v in events)),parsers={})
    for parser in PARSERS:
        groups={}
        rows=[encode(v,groups,parser) for v in events]
        out=panel['parsers'][parser]=dict(invalid=sum(v<0 for v,_,_ in rows),
                                          positive=sum(g for _,g,_ in rows),methods={})
        for method in METHODS:
            result=engine.run(method,iter(rows).__next__)
            out['methods'][method]=asdict(result)
    return panel


def analyze(engine,tok,slots,eos,gold):
    return {str(k):summary(engine,tok,slots,eos,gold,k) for k in (128,512)}


def main(args):
    engine=Engine(offline=args.offline)
    raw=json.loads(args.source.read_text())
    tok,items,rev,_=setup()
    assert raw['model_revision']==rev and len(items)==len(raw['questions'])==2
    results=dict(scope='Two newly generated CPU batches, each fully billed. Short cap is a '
                       'prefix of the longer generation. Simulated charges are not GPU timings. '
                       'Random streams differ from the earlier GPU pilot.',
                 source_sha256=sha256(args.source.read_bytes()).hexdigest(),
                 metadata={k:v for k,v in raw.items() if k!='questions'},questions=[])
    for item,row in zip(items,raw['questions']):
        obs=analyze(engine,tok,row['slots'],raw['eos'],item['ground_truth'])
        results['questions'].append(dict(index=row['index'],seed=row['seed'],observed=obs))
        for k,val in obs.items():
            print(row['index'],k,'unfinished',val['unfinished'],val['channels'],
                  'full / combined',[(p,o['methods']['full']['score'],o['methods']['combined']['calls'])
                                      for p,o in val['parsers'].items()])
    write(args.out,results)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=BASE/'baseline_cpu.json')
    p.add_argument('--out',type=Path,default=BASE/'baseline_cpu_report.json')
    p.add_argument('--offline',action='store_true')
    main(p.parse_args())

"""Compare the locked signs to conditional risks on held-out questions."""
from argparse import ArgumentParser
import json
from pathlib import Path

from . import data, forecast as f, fresh_qa as qa, fresh_qa_generate as g

def run(args):
    suffix='_smol' if args.smol else ''
    path=args.out/('extra'+suffix+'_votes.json')
    output=args.out/('extra'+suffix+'.json')
    if args.replay:
        votes=json.loads(path.read_text())
    else:
        votes=qa.encode(args,followup=True)
        args.out.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(votes,separators=(',',':'))+'\n')
    pilot=json.loads((qa.OUT/('fresh_qa'+suffix+'.json')).read_text())
    train=json.loads((qa.OUT/('fresh_qa'+suffix+'_votes.json')).read_text())
    assert pilot['model']==votes['model']==train['model']
    assert set(votes['tasks'])==set(f.TASKS)
    pred=json.loads(f.OUT.read_text())['models'][votes['model']]
    assert pred['votes_sha256']==pilot['votes_sha256']
    assert data.digest(f.OUT)==votes['collection']['forecast']
    results=qa.evaluate(votes,size=f.N,modes=('strict',))
    results.update(votes_sha256=data.digest(path),forecast=data.digest(f.OUT),
                   unit='Conditional RMSE in pp, gains in squared pp, generation tokens saved in percent.')
    for task,rows in votes['tasks'].items():
        assert set(i for i,_ in rows).isdisjoint(i for i,_ in train['tasks'][task])
        cell=results['tasks'][task]
        bill=cell['pilot_tokens']=pilot['tasks'][task]['strict']['full_tokens']
        test=cell['strict']
        cell['forecasts']={}
        for method in ('combined','veto4'):
            expected=pred['tasks'][task][method]
            obs=test['decomposition'][method]['mse_gain_pp2']
            net=test['methods'][method]['saving_pct']-100*bill/test['full_tokens']
            record=cell['forecasts'][method]=dict(heldout_gain_pp2=obs,net_saving_pct=net)
            for key,direction in [('pairs',expected['pairs']['adjust']),('plugin',expected['plugin']['adjust']),
                                  ('always',True),('never',False)]:
                score=test['methods'][method if direction else method+'_raw']
                record[key]=dict(adjust=direction,correct=bool(obs>0 if direction else obs<0),
                                 rmse_pp=score['rmse_pp'],bias_pp=score['bias_pp'])
            print('Forecast',task,method,'gain',obs,'net',net,'correct',
                  [k for k in ('pairs','plugin','always','never') if record[k]['correct']])
        cell['blocks']=[]
        for start in range(0,f.N,g.N):
            block=rows[start:start+g.N]
            scores=qa.pt.evaluate(qa.pt.extract(*f.arrays(block)),qa.DESIGNS)
            cell['blocks'].append(scores)
    if args.replay:
        qa.check(results,json.loads(output.read_text()))
    else:
        output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--smol',action='store_true')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--data',type=Path,default=g.DEFAULT)
    p.add_argument('--model-dir',type=Path,default=g.MODEL)
    p.add_argument('--out',type=Path,default=qa.OUT)
    run(p.parse_args())

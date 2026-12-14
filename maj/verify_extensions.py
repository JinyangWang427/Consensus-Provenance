"""Check the fresh experiments, matched costs and prospective signs with the standard library."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from . import asc_transfer_verify, novel_archive_verify, bounds

SRC=Path(__file__).resolve().parent
OUT=SRC.parent/'results/maj'

def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())

def digest(name):
    return sha256((SRC/name if '.' in name else OUT/(name+'.json')).read_bytes()).hexdigest()

def close(a,b):
    assert isclose(a,b,abs_tol=1e-9,rel_tol=1e-9),(a,b)

def check():
    bounds.verify()
    novel_archive_verify.verify(False)
    novel_archive_verify.verify(True)
    asc_transfer_verify.verify()
    native=read('fresh_native')
    assert native['collector_sha256']==digest('fresh_qa_generate.py')
    assert native['protocol_sha256']==digest('fresh_qa_protocol.md')
    assert native['smol_protocol_sha256']==digest('fresh_smol_protocol.md')
    assert native['sources_sha256']==digest('fresh_qa_sources.json')
    controls=read('fresh_controls')['datasets']
    forecast=read('forecast')
    audit=read('followup_audit')
    assert audit['forecast_sha256']==digest('forecast')
    assert audit['plan_sha256']==forecast['plan']==digest('followup_protocol.md')
    wins=Counter()
    bootstrap=read('qa_resample')
    adaptive=read('fresh_adaptive')
    assert bootstrap['draws']==10000
    all_test=[]
    actual_tokens=0
    total=0
    matched=0
    for suffix in ('','_smol'):
        key='fresh_qa'+suffix
        pilot=read(key)
        votes=read(key+'_votes')
        follow=read('extra'+suffix)
        hold=read('extra'+suffix+'_votes')
        batch=read('fresh_review'+suffix)
        who=votes['model']
        stem='extra'+suffix
        assert bootstrap['inputs'][stem]==digest(stem+'_votes')
        assert adaptive['transfer'][stem]['votes_sha256']==digest(stem+'_votes')
        assert adaptive['oracle'][key]['votes_sha256']==digest(key+'_votes')
        control=controls[key]
        pred=forecast['models'][who]
        receipt=audit['models'][who]
        assert who==control['model']==pilot['model']==hold['model']==follow['model']
        assert batch['results_sha256']==digest(key)
        assert (batch['votes_sha256']==pilot['votes_sha256']==control['votes_sha256']==pred['votes_sha256']
                ==receipt['pilot_votes_sha256']==digest(key+'_votes'))
        assert follow['votes_sha256']==receipt['votes_sha256']==digest('extra'+suffix+'_votes')
        assert receipt['results_sha256']==digest('extra'+suffix)
        assert hold['collection']['followup_code']==digest('followup_generate.py')
        assert hold['collection']['forecast']==follow['forecast']==digest('forecast')
        assert votes['collection']==batch['raw']['info']
        assert votes['collection']['code']==native['collector_sha256']
        assert votes['collection']['plan']==native['protocol_sha256']
        if suffix:
            assert votes['collection']['wrapper']==digest('fresh_smol.py')
        native_model=native['smol' if suffix else 'qwen']
        assert native_model['revision']==votes['collection']['model']
        for task,cell in pilot['tasks'].items():
            actual_tokens+=cell['strict']['full_tokens']
            ref=native_model['tasks'][task]
            assert ref['passed'] and ref['collector_sha256']==ref['native_repeated_sha256']
            assert ref['collector_forward_sizes']==ref['expected_forward_sizes']
            for method in ('combined','veto4'):
                ctl=control['tasks'][task]['methods'][method]
                x=cell['strict']['methods'][method]
                close(ctl['saving_pct'],x['saving_pct'])
                close(ctl['corrected_rmse_pp'],x['rmse_pp'])
                assert x['rmse_pp']<min(ctl['fixed_oracle']['best']['rmse_pp'],ctl['srs']['rmse_pp'])
                matched+=1
        for bank,n in [(votes,500),(hold,1500)]:
            for task,rows in bank['tasks'].items():
                assert len(rows)==len({i for i,_ in rows})==n
                assert all(len(row)==32 for _,row in rows)
                total+=n*32
        for task,cell in follow['tasks'].items():
            assert not set(i for i,_ in votes['tasks'][task]).intersection(i for i,_ in hold['tasks'][task])
            checked=receipt['tasks'][task]
            actual_tokens+=cell['strict']['full_tokens']
            all_test.append(cell)
            for rule in ('combined','veto4'):
                target=cell['strict']['methods'][rule]
                ctl=adaptive['transfer'][stem]['tasks'][task][rule]
                assert ctl['corrected']==target
                if rule=='combined':
                    assert ctl['adaptive']['saving_pct']<target['saving_pct']
                    assert ctl['adaptive']['rmse_pp']>target['rmse_pp']
                b=bootstrap['tasks'][task][stem][rule]
                close(b['saving_pct']['full'],target['saving_pct'])
                close(b['raw_minus_adjusted_rmse_pp']['full'],
                      cell['strict']['methods'][rule+'_raw']['rmse_pp']-target['rmse_pp'])
            assert cell['pilot_tokens']==pilot['tasks'][task]['strict']['full_tokens']==checked['pilot_tokens']
            for x,y in zip([cell['strict'],*cell['blocks']],[checked['strict'],*checked['blocks']],strict=True):
                close(x['target_pct'],y['target_pct'])
                assert x['full_tokens']==y['full_tokens']
                for method,v in x['methods'].items():
                    for name in ('rmse_pp','bias_pp','saving_pct'):
                        close(v[name],y['methods'][method][name])
            for method,v in cell['forecasts'].items():
                signs=checked['signs'][method]
                close(v['net_saving_pct'],checked['strict']['methods'][method]['net_saving_pct'])
                close(v['heldout_gain_pp2'],signs['realized_gain_pp2'])
                for choice,ok in signs['correct'].items():
                    if choice in ('pairs','plugin'):
                        assert v[choice]['adjust']==pred['tasks'][task][method][choice]['adjust']
                    assert v[choice]['correct']==ok
                    wins[choice]+=int(ok)
    assert actual_tokens==2388922
    for rule,b in bootstrap['pooled'].items():
        def rms(k):
            return (sum(c['strict']['methods'][k]['rmse_pp']**2 for c in all_test)/4)**.5
        close(b['raw_minus_adjusted_rmse_pp']['full'],rms(rule+'_raw')-rms(rule))
        close(b['saving_pct']['full'],sum(c['strict']['methods'][rule]['saving_pct'] for c in all_test)/4)
    assert total==288000 and matched==12 and dict(wins)==audit['correct_signs']
    print('Checked',total,'slots and',matched,'cost matches. Direction hits out of eight',dict(wins))

if __name__=='__main__':
    assert __debug__
    check()

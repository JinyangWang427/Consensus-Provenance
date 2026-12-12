"""Consistency checks requiring only the archived JSON results."""
from pathlib import Path
import argparse
import json
import math
from hashlib import sha256


ROOT=Path(__file__).resolve().parents[1]/'results/maj'


def compare(a,b,key):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),key
        for k in a:
            compare(a[k],b[k],key+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),key
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,key+f'/{i}')
    elif isinstance(a,float):
        assert math.isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-8),(key,a,b)
    else:
        assert a==b,(key,a,b)


def check(root):
    read=lambda f:json.loads((root/(f+'.json')).read_text())
    s=read('scores')
    assert set(s).isdisjoint(read('last/scores'))
    s.update(read('last/scores'))
    tasks=read('tasks')
    assert len(s)==21 and sum(map(len,tasks.values()))==76
    assert sum(s[k]['n'] for k in tasks)==49910
    upstream=read('upstream')
    assert upstream['mismatches']==0 and upstream['pairs']['comparisons']==2640
    for k,item in s.items():
        rows=item['rules']
        assert len(rows)==11
        for rule,r in rows.items():
            compare(r['target_pct'],rows['veto3']['target_pct'],k)
            for rate,test in r['audits'].items():
                p=test['pooled']
                assert p['bias_pp']==0 and 0<=p['cost_pct']<=100.0000001
                if float(rate):
                    compare(p['cost_pct'],test['ipw']['cost_pct'],k+'/same cost')
                    assert p['rmse_pp']<=test['independent']['rmse_pp']+1e-10<=test['ipw']['rmse_pp']+2e-10
            if rule.startswith('veto') or rule=='four':
                assert r['no_overlap_bad']==0
    t=read('transfer')
    stability=read('stability')
    assert t['frozen_sha256']==stability['frozen_sha256']==sha256((root/'frozen.json').read_bytes()).hexdigest()
    hold=t['transfer']
    compare(hold['target_pct'],s['gsm_new/32']['rules']['veto3']['target_pct'],'held target')
    for key,row in t['sources'].items():
        v=s[key+'/32']['rules']['veto3']['audits']['0.0']['pooled']
        for metric in ('cost_pct','rmse_pp'):
            compare(row['veto3'][metric],v[metric],key+'/'+metric)
    compare(hold['independent']['rmse_pp'],stability['variants']['original']['independent']['rmse_pp'],'same schedule')
    for k,x in stability['variants'].items():
        for method in ('audited_naive','ipw','independent','audit_only'):
            compare(x[method]['cost_pct'],x['pooled']['cost_pct'],k+'/shared cost')
        assert x['pooled']['rmse_pp']<=x['audit_only']['rmse_pp']<=x['independent']['rmse_pp']
    assert read('interval')['certificate']['histograms']==43820
    gap=read('gap')['sources']
    screened=read('screen')['sources']
    for name,row in gap.items():
        standard=s[name+'/32']['rules']['veto3']['audits']['0.0']['pooled']
        assert row['veto3']['uncorrectable']==0 and row['gap3']['uncorrectable']>0
        compare(row['veto3']['no_audit_pooled'],standard,name+'/independent recurrence')
        compare(screened[name]['methods']['veto3']['corrected'],standard,name+'/veto replication')
    assert len(screened)==26
    control=read('screen_control')['sources']
    mt=read('mt')
    assert len(mt['pairs'])==len(mt['cells'])==42 and sum(row['n'] for row in mt['cells'].values())==14502
    assert sum(row['n']>=500 for row in mt['cells'].values())==12
    for k,row in {**screened,**mt['cells']}.items():
        for name,unit in row['methods'].items():
            result=unit['corrected']
            assert result['bias_pp']==0
            compare(unit['raw']['cost_pct'],result['cost_pct'],k+'/matched')
            assert unit['passes']==(result['rmse_pp']<=.5 and result['cost_pct']<=75.)
            if name=='combined' and result['completion_min'] is not None:
                assert result['completion_min']>=-1.015 and result['completion_max']<=3.015
        item=row.get('control',control.get(k))
        if item:
            for target,bound in item['audit_only'].items():
                limit=.5 if target=='half' else row['methods']['combined']['corrected']['rmse_pp']
                assert bound['calibration']['rmse_pp']<=limit+1.e-6
    for key,n in [('all',0),('large',500)]:
        sub=[r for r in mt['cells'].values() if r['n']>=n]
        for policy in ('veto3','combined','zeros','truncated'):
            assert sum(r['methods'][policy]['passes'] for r in sub)==mt['summary'][key][policy]['passed']
    z=read('zero_frontier')
    assert z['cells'].keys()==mt['cells'].keys()
    assert sum(100-v['methods']['combined']['corrected']['cost_pct']-z['cells'][k]['matched']['mixture_saving_pct']>1.e-8
               for k,v in mt['cells'].items())==z['mt_summary']['cheaper_combined']
    assert len(z['sources'])==22
    print('Checked 26 grade-screen evaluations, 42 OLMo panels and 42 ranking comparisons.')
    if root.resolve()!=ROOT.resolve():
        files=list(ROOT.rglob('*.json'))
        for file in files:
            key=file.relative_to(ROOT)
            compare(json.loads(file.read_text()),json.loads((root/key).read_text()),str(key))
        print('Regenerated JSON agrees with',len(files),'archived files.')
    print('Verified 21 evaluations, 76 external task/seed groups, cost accounting and held-out comparisons.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT)
    check(parser.parse_args().results)

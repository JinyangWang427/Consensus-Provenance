"""Consistency checks requiring only the archived JSON results."""
from pathlib import Path
import argparse
import json
import math
from hashlib import sha256


ROOT=Path(__file__).resolve().parents[1]/'results/maj'
# Contract of replay.sh. Other experiments share the archive directory but
# rebuild independently. Require every base artifact even on a partial replay.
BASE_RESULTS=(
    'asc_ablation','asc_native','cap_control','check_open','combined','frontier',
    'frozen','gap','interval','last/scores','lock','mean_interval','mt','scores',
    'screen','screen_control','screen_replay','stability','tasks','transfer',
    'uncertainty','upstream','worst','zero_frontier',
)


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
    native=read('asc_native')
    assert native['files']==76 and len(native['eligible_files'])==76
    assert native['source_sha256']==upstream['asc']['sha256']
    for method, row in native['summary']['release'].items():
        assert row['rows']==50191 and not any(row[k] for k in ('grade_mismatches','stop_mismatches','callback_mismatches'))
        eligible=native['summary']['eligible'][method]
        assert eligible['rows']==49910
        for k in ('rows','native_correct','calls','changed_grades'):
            assert sum(v[method][k] for v in native['eligible_files'].values())==eligible[k]
    check=read('check_open')
    assert check['asc']==upstream['asc']['revision'] and check['f2r']==upstream['f2r']['revision']
    assert not check['mismatches'] and check['stream_checks']==350442 and len(check['sources'])==48
    for k,row in check['sources'].items():
        ref=row['results']['full']
        assert ref['mean_calls']==32 and ref['saved_pct']==0
        compare(ref['estimate_pct'],row['results']['majority']['estimate_pct'],k+'/uniform tie')
        assert row['terminal_tie_decision_differences']<=row['ties']
    aba=read('asc_ablation')
    assert aba['checks']==35872
    for name,row in aba['sources'].items():
        ref=s[name+'/32']['rules']['asc95']['audits']['0.1']
        assert row['score_checks']==8*row['rows'] and row['audit_assignments']==2*row['rows']
        for m,error in row['conditional_rmse_pp'].items():
            compare(error,ref[m]['rmse_pp'],name+'/paired ASC '+m)
            compare(row['expected_saving_pct'],100-ref[m]['cost_pct'],name+'/paired cost '+m)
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
    caps=read('cap_control')['cuts']
    for mode,source in [('flexible','gsm_new'),('explicit','gsm_new-explicit')]:
        raw=caps['released'][mode]
        compare(raw['full_score_pct'],screened[source]['target_pct'],source+'/released target')
        assert raw['changed_full_grades']==0 and caps['released']['counts']['cut']==0
        assert caps['128']['counts']['cut']>=caps['512']['counts']['cut']
        for method,units in raw['methods'].items():
            if method in ('asc95','f2r'):
                ref=s[source+'/32']['rules'][method]['raw'] if source+'/32' in s else None
            else:
                ref=screened[source]['methods'][method]['corrected']
            if ref is not None:
                compare(units['conditional_rmse_pp'],ref['rmse_pp'],source+'/'+method+'/RMSE')
                compare(units['expected_saved_pct'],100-ref['cost_pct'],source+'/'+method+'/cost')
            compare(units['released_order_score_pct'],check['sources'][source]['results'][method]['estimate_pct'],
                    source+'/'+method+'/order')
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
    direct=read('screen_replay')
    assert len(direct['cells'])==47 and direct['summary']['callback_checks']==37972
    assert not direct['summary']['six_mcse_alerts']
    for key,cell in {**mt['cells'],**{n:screened[n] for n in gap}}.items():
        compare(check['sources'][key]['results']['full']['estimate_pct'],cell['target_pct'],key+'/open score')
        for method in ('combined','zeros'):
            q=direct['cells'][key][method]
            assert cell['methods'][method]['passes']==q['analytic_pass']
            if q['replay_pass']!=q['analytic_pass']:
                extra=direct['post_hoc_recheck']['cells'][key][method]
                assert extra['replay_pass']==q['analytic_pass']
    print('Verified native ASC replication, streaming backends and independent order simulations.')
    z=read('zero_frontier')
    assert z['cells'].keys()==mt['cells'].keys()
    assert sum(100-v['methods']['combined']['corrected']['cost_pct']-z['cells'][k]['matched']['mixture_saving_pct']>1.e-8
               for k,v in mt['cells'].items())==z['mt_summary']['cheaper_combined']
    assert len(z['sources'])==22
    print('Checked 26 grade-screen evaluations, 42 OLMo panels and 42 ranking comparisons.')
    if root.resolve()!=ROOT.resolve():
        for name in BASE_RESULTS:
            compare(read(name),json.loads((ROOT/(name+'.json')).read_text()),name)
        print('Regenerated JSON agrees with',len(BASE_RESULTS),'archived files.')
    print('Verified 21 evaluations, 76 external task/seed groups, cost accounting and held-out comparisons.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT)
    check(parser.parse_args().results)

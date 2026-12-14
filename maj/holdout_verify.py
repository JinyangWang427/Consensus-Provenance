"""Check the stored external results without downloads or model inference."""
import json
from hashlib import sha256
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]


def verify(source):
    out=json.loads((ROOT/f'results/maj/holdout_{source}.json').read_bytes())
    lite=source=='lite'
    assert out['source']==source
    keys=['protocol','sources']+(['addendum'] if lite else [])
    for key in keys:
        ext='json' if key=='sources' else 'md'
        assert out[key+'_sha256']==sha256((ROOT/f'maj/holdout_{key}.{ext}').read_bytes()).hexdigest()
    audit=out['audit']
    assert len(audit)==(4 if lite else 80)
    for row in audit.values():
        assert row['missing_length_check']==row['zero_bill_slots']==row['missing_positive']==0
        assert row['different_gold_from_first_config']==row['different_prompts_from_first_config']==0
        assert row['grade_conflict_panels']==0
        assert row['independent_panel_checks']==(700 if lite else 6)
        if lite:
            assert row['upper_grade_disagreement']==row['evalscope_label_mismatch']==0
    targets={}
    for v,items in out['conditions'].items():
        assert len(items)==(56 if lite else 160)
        index={(i['model'],i['task'],i['group'],i['start']):(i['full_tokens'],i['size']) for i in items}
        assert len(index)==len(items) and index==targets.setdefault(source,index)
        rec=out['summaries'][v]['overall']
        assert rec['conditions']==len(items)
        for m in rec['methods']:
            results=[i['methods'][m] for i in items]
            assert all(i['size']==(500 if lite else 30) for i in items)
            assert all(0<=r['saving_pct']<=100 and r['rmse_pp']>=abs(r['bias_pp'])-1.e-12 for r in results)
            assert isclose(mean(r['saving_pct'] for r in results),rec['methods'][m]['saving_pct'])
            assert isclose(sqrt(mean(r['rmse_pp']**2 for r in results)),rec['methods'][m]['rmse_pp'])
            assert sum(r['rmse_pp']<=.5 and r['saving_pct']>=25 for r in results)==rec['methods'][m]['passed']
        for row in items:
            a,b=row['methods']['combined'],row['methods']['raw']
            assert a['bias_pp']==0 and a['saving_pct']==b['saving_pct']
        print(source,v,rec['methods']['raw']['rmse_pp'],rec['methods']['combined']['rmse_pp'])
    if not lite:
        return
    items=out['conditions']['published']
    stats=out['size_diagnostic']
    assert len(stats)==8
    for k,diag in stats.items():
        model,offset=k.split('/')
        group=[x for x in items if x['model']==model and x['start']==int(offset)]
        n=diag['n']
        assert len(group)==7 and n==3500
        assert isclose(mean(x['target_pct'] for x in group),diag['target_pct'])
        def m(key):
            return [x['methods'][key] for x in group]
        total=sum(i['full_tokens'] for i in group)
        weighted=sum(i['full_tokens']*r['saving_pct'] for i,r in zip(group,m('combined')))/total
        assert isclose(weighted,diag['saving_pct'])
        # Reconstruct the 3,500-item mean from seven independent 500-item mean errors.
        for raw,stored in [('raw','raw'),('combined','corrected')]:
            b=mean(x['bias_pp'] for x in m(raw))
            v=sum(x['rmse_pp']**2-x['bias_pp']**2 for x in m(raw))/49
            assert isclose(sqrt(b*b+v),diag['subsets']['3500'][stored],abs_tol=1.e-10)
        for s,record in diag['subsets'].items():
            assert isclose(record['raw']**2*int(s)/1.e4,diag['mean_R']+(int(s)-1)*diag['pair'])
            assert isclose(record['corrected']**2*int(s)/1.e4,diag['mean_R']+diag['mean_penalty'])
    for n in (30,500,1000,2000,3500):
        rs=[s['subsets'][str(n)] for s in stats.values()]
        print('uniform subsets',n,*(sqrt(mean(r[k]**2 for r in rs)) for k in ('raw','corrected')),
              'lower',sum(x['raw']>x['corrected'] for x in rs))
    pair=mean(x['pair'] for x in stats.values())
    print('crossover',1+mean(x['mean_penalty'] for x in stats.values())/pair if pair>0 else None)


if __name__=='__main__':
    assert __debug__
    for source in ('trace','lite'):
        verify(source)

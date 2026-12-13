"""Check the new archived experiment suite without model or dataset access."""
from hashlib import sha256
from math import isclose, sqrt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results/maj'
EXTRAS = ('parser_audit','compare_audit','olmo_audit','price_transfer','price_checks',
          'price_batch','price_frontier','price_risk','gsm_policy','gsm_transfer')


def close(a,b):
    assert isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-8),(a,b)


def check(root=ROOT):
    if not __debug__:
        raise RuntimeError('Assertions required')
    read=lambda k:json.loads((root/(k+'.json')).read_text())
    digest=lambda k:sha256((root/(k+'.json')).read_bytes()).hexdigest()
    compare=read('compare_audit')
    assert compare['totals']['panels']==25031 and len(compare['cells'])==57
    assert compare['max_abs_aggregate_difference_pp']<1.e-8
    parser=read('parser_audit')['blocks']
    for block in parser.values():
        assert block['frozen']['candidates']==483*32
        for method in block.values():
            assert method['floor_L16_pp']<=method['rmse_pp']+1.e-10
        assert block['currency_explicit']['floor_L16_pp']>.5
    assert sum(b['currency']['changed_values'] for b in parser.values())==110
    assert sum(b['currency']['new_hits'] for b in parser.values())==20
    olmo=read('olmo_audit')
    assert len(olmo['cells'])==olmo['upstream_metrics_verified_cells']==42
    assert olmo['matched_gold_questions']==1319
    assert olmo['totals']['text_gap15_filtered_matched']==1505
    gsm=read('gsm_transfer')
    assert gsm['lock_sha256']==digest('gsm_policy') and len(gsm['panels'])==4
    for name,row in gsm['panels'].items():
        policy=read('gsm_policy')['models'][name.split('@')[0]]
        assert len(row['methods'])==len(policy['designs'])==14
        for method,obs in row['methods'].items():
            assert obs['rmse_pp']>=abs(obs['bias_pp']) and 0<=obs['saving_pct']<=100
            if 'net_saving_pct' in obs:
                close(obs['net_saving_pct'],obs['saving_pct']-100*policy['calibration_tokens']/row['full_tokens'])
    transfer=read('price_transfer')
    batch=read('price_batch')
    traces=read('price_checks')
    assert traces['price_sha256']==batch['price_sha256']==digest('price_transfer')
    assert traces['totals']['stream_traces']==24800 and traces['totals']['full_blocks']==96
    assert transfer['split']==traces['split'] and transfer['split']['blocks']==12
    risk=read('price_risk')
    frontier=read('price_frontier')
    assert frontier['threshold_checks']==5760 and risk['trials']==10000
    for model in ('qwen','llama'):
        b=batch['models'][model]['aggregated']
        for method in ('combined','asc90','asc95','f2r'):
            series=[b[str(k)]['methods'][method]['generated_saving_pct'] for k in batch['batches']]
            assert series==sorted(series,reverse=True) and abs(series[-1])<1.e-9
            assert b['1']['methods'][method]['abs_gap_pp']<.1
        obj=transfer['models'][model]
        for v in obj['design'].values():
            close(sum(v['weights'].values())+v['full'],1.)
            assert min([v['full'],*v['weights'].values()])>=-1.e-10
        for name,block in obj['blocks'].items():
            assert len(block['cells'])==12
            for k,s in block['summary'].items():
                scores=[x['methods'][k] for x in block['cells']]
                close(s['mean_saving_pct'],sum(z['saving_pct'] for z in scores)/12)
                close(s['rms_pp'],sqrt(sum(z['rmse_pp']**2 for z in scores)/12))
                assert s['passed']==sum(z['rmse_pp']<=.5 and z['saving_pct']>=25 for z in scores)
            if name.startswith('original'):
                assert block['summary']['combined']['passed']==12
        tests=frontier['models'][model]['cells']
        assert len(tests)==24
        for row in tests:
            ref=obj['blocks']['original'+str(row['start'])]['cells'][row['index']]['methods']['combined']
            assert row['combined']==ref
            for k,limit in [('half',.5),('matched',ref['rmse_pp'])]:
                assert row[k]['rmse_pp']<=limit+1.e-8
                assert row[k]['saving_pct']>=row[k]['single_saving_pct']-1.e-8
        for key in ('asc90','combined'):
            exact=sqrt(sum(obj['blocks']['original'+i]['summary'][key]['rms_pp']**2 for i in ('0','32'))/2)
            s=risk['models'][model]['summary'][key]
            assert abs(s['rms_pp']-exact)<.005 and s['exceed_one']<=s['exceed_half']
    for kind in ('original','finished'):
        delta=transfer[kind]['per_group_gain_pp']
        close(sum(delta)/len(delta),transfer[kind]['mean_gain_pp'])
    print('Verified 57 audit cells, both GSM formats, 42 OLMo cells, 96 PRICE conditions, '
          '24,800 stream traces, risk, batch costs and pairwise oracle comparisons.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT)
    check(p.parse_args().results)

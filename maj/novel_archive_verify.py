"""Recompute aggregate risks and accounting from the saved cells, standard library only."""
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'combined','raw','asc90','asc95','f2r','veto4','veto4_raw'}


def same(x, y):
    assert isclose(x, y, abs_tol=1e-11), (x, y)


def verify_cells(cells, summary):
    assert summary['conditions'] == len(cells)
    assert set(summary['methods']) == METHODS
    for key, stats in summary['methods'].items():
        ms = [x['methods'][key] for x in cells]
        assert all(0 <= m['saving_pct'] <= 100 and m['rmse_pp'] >= abs(m['bias_pp'])-1e-12 for m in ms)
        same(stats['mean_abs_bias_pp'], mean(abs(m['bias_pp']) for m in ms))
        same(stats['rmse_pp'], sqrt(mean(m['rmse_pp']**2 for m in ms)))
        same(stats['saving_pct'], mean(m['saving_pct'] for m in ms))
        assert stats['passed'] == sum(m['rmse_pp'] <= .5 and m['saving_pct'] >= 25 for m in ms)
    for adj, raw in [('combined','raw'), ('veto4','veto4_raw')]:
        delta = []
        for x in cells:
            a,b = x['methods'][adj],x['methods'][raw]
            assert a['bias_pp'] == 0 and a['saving_pct'] == b['saving_pct']
            delta.append(a['rmse_pp'] - b['rmse_pp'])
        assert summary[adj+'_vs_raw'] == dict(lower=sum(x<-1e-10 for x in delta),
            higher=sum(x>1e-10 for x in delta), tied=sum(abs(x)<=1e-10 for x in delta))


def verify_union(union, parts):
    # Each question has an independent random reveal. Add biases before squaring.
    n = union['size']
    assert sum(x['size'] for x in parts) == n
    assert sum(x['full_tokens'] for x in parts) == union['full_tokens']
    same(sum(x['target_pct']*x['size'] for x in parts)/n, union['target_pct'])
    for key, result in union['methods'].items():
        total_bias = variance = saved = 0.
        for x in parts:
            m = x['methods'][key]
            total_bias += m['bias_pp']*x['size']
            variance += (m['rmse_pp']**2-m['bias_pp']**2)*x['size']**2
            saved += m['saving_pct']*x['full_tokens']
        same(saved/union['full_tokens'], result['saving_pct'])
        same(total_bias/n, result['bias_pp'])
        same(sqrt(variance+total_bias**2)/n, result['rmse_pp'])


def verify(deep):
    stem = 'novel_archive_deep' if deep else 'novel_archive'
    obj = json.loads((ROOT/'results/maj'/f'{stem}.json').read_bytes())
    for key, ext in [('protocol','md'), ('sources','json')]:
        path = ROOT/'maj'/f'{stem}_{key}.{ext}'
        assert obj[key+'_sha256'] == sha256(path.read_bytes()).hexdigest()
    versions = ('math','literal') if deep else ('boxed','finished','evalscope')
    expected = set(versions) | {'union_'+v for v in versions}
    assert set(obj['conditions']) == set(obj['summary']) == expected
    for k, cells in obj['conditions'].items():
        verify_cells(cells, obj['summary'][k])
    bills = {}
    for v in versions:
        small, large = obj['conditions'][v], obj['conditions']['union_'+v]
        for x in small+large:
            key = (x.get('model'), x.get('start'), x.get('task'), x.get('group'))
            assert bills.setdefault(key, (x['size'],x['full_tokens'])) == (x['size'],x['full_tokens'])
            assert 0 <= x['target_pct'] <= 100
        if deep:
            n = obj['inventory']['retained']
            assert len(large) == 1 and large[0]['size'] == n
            assert large[0]['full_tokens'] == obj['audit']['tokens'] and obj['audit']['slots'] == n*32
            assert [x['group'] for x in small] == list(range(n//500))
            assert all(x['size']==500 for x in small) and obj['remainder'] == n%500
        else:
            assert len(small) == 40 and len(large) == 8 and obj['repeated_prompts']==0
            assert len({(x['model'],x['start']) for x in large}) == 8
            assert sum(x['full_tokens'] for x in large) == sum(a['tokens'] for a in obj['audit'].values())
            for u in large:
                parts = [x for x in small if (x['model'], x['start']) == (u['model'],u['start'])]
                assert len({x['task'] for x in parts}) == len(parts) == 5
                assert u['size'] == obj['questions']
                verify_union(u, parts)
    print(stem, 'verified', sum(map(len,obj['conditions'].values())), 'conditions including sensitivities')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    verify(False)
    verify(True)

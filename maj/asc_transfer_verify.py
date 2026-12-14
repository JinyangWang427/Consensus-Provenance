"""Check ASC replay summaries from the archived file statistics alone."""
from hashlib import sha256
import json
from math import sqrt, isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/maj'
METHODS = ('veto4_raw','veto4','combined_raw','combined','asc90','asc95','f2r')


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def close(a,b):
    assert isclose(a,b,abs_tol=1e-9,rel_tol=1e-9), (a,b)


def rms(values):
    return sqrt(fmean(v*v for v in values))


def check(rows,summary):
    def compare(cells,report):
        assert report['conditions']==len(cells)
        assert report['rows']==sum(r['n'] for r in cells)
        for key in METHODS:
            values=[r['methods'][key] for r in cells]
            meta=report['methods'][key]
            close(meta['saving_pct'],fmean(v['saving_pct'] for v in values))
            close(meta['rmse_pp'],rms(v['rmse_pp'] for v in values))
            close(meta['mean_abs_bias_pp'],fmean(abs(v['bias_pp']) for v in values))
            assert meta['passed']==sum(v['saving_pct']>=25 and v['rmse_pp']<=.5 for v in values)
            if key in ('veto4','combined'):
                deltas=[]
                for v,r in zip(values,cells):
                    raw=r['methods'][key+'_raw']
                    assert v['saving_pct']==raw['saving_pct'] and v['bias_pp']==0
                    deltas.append(v['rmse_pp']-raw['rmse_pp'])
                assert meta['lower']==sum(d< -1e-10 for d in deltas)
                assert meta['higher']==sum(d>1e-10 for d in deltas)
                assert meta['tied']==sum(abs(d)<=1e-10 for d in deltas)
    compare(rows,summary['overall'])
    for field in ('task','model'):
        assert set(summary[field])=={r[field] for r in rows}
        for name,report in summary[field].items():
            compare([r for r in rows if r[field]==name],report)
    for key in METHODS:
        cells=[r['methods'][key] for r in summary['task'].values()]
        close(summary['equal_task'][key]['rmse_pp'],rms(m['rmse_pp'] for m in cells))
        close(summary['equal_task'][key]['saving_pct'],fmean(m['saving_pct'] for m in cells))


def verify():
    assert __debug__, 'Checks require assertions enabled'
    main=DATA/'asc_transfer.json'
    x=json.loads(main.read_bytes())
    dup=json.loads((DATA/'asc_transfer_duplicates.json').read_bytes())
    assert checksum(main)==dup['original_sha256']
    assert checksum(ROOT/'maj/asc_transfer_protocol.md')==x['protocol_sha256']
    assert checksum(ROOT/'maj/asc_transfer_addendum.md')==dup['addendum_sha256']
    for k in ('asc_native','tasks'):
        assert checksum(DATA/(k+'.json'))==x[k+'_sha256']
    native=json.loads((DATA/'asc_native.json').read_bytes())
    prior=json.loads((DATA/'tasks.json').read_bytes())
    assert native['archive_sha256']==x['archive_sha256']==dup['archive_sha256']
    assert native['source_sha256']==x['upstream_sha256']
    assert len(dup['shared_files'])==3
    removed={tuple(name) for group in dup['shared_files'].values() for name in group}
    assert len(removed)==6
    def identity(row):
        return row['model'],row['task'],row['seed']
    for w,K,files in [('first32',32,76),('next32',32,7),('tail24',24,7)]:
        rows=x['conditions'][w]
        assert len(rows)==len(set(map(identity,rows)))==files
        expected=x['inventory']['64']+(x['inventory']['40'] if w=='first32' else 0)
        assert expected==sum(r['n'] for r in rows)
        if w=='first32':
            assert sum(r['excluded'] for r in rows)==x['inventory']['1']
            assert x['reuse']['previous_40_slots_verified']==40*expected
            assert x['reuse']['previously_unseen_eligible_questions']==0
        for label,counts in x['release_order_parity'][w].items():
            assert counts['rows']==expected and expected<=counts['calls']<=K*expected
            assert 0<=counts['tie_changed']<=counts['terminal_ties']<=expected
            if label=='full':
                assert counts['calls']==K*expected
        check(rows,x['summaries'][w])
        for r in rows:
            n=r['n']
            model,task,seed=identity(r)
            assert K==r['K'] and prior[f'asc-{model}/40'][f'{task}/{seed}']['veto4']['n']==n
            for key in METHODS:
                v=r['methods'][key]
                close(v['saving_pct'],100*(1-v['calls']/K))
                assert 0<=v['completion_pct']<=100 and 0<=v['never_complete']<=n
                assert set(map(int,v['subsets']))=={m for m in (30,100,250,500,1000,n) if m<=n}
                for size,val in v['subsets'].items():
                    m=int(size)
                    close(val**2,1e4*(v['mean_sq_error']+(m-1)*v['pair'])/m)
                close(v['subsets'][str(n)],v['rmse_pp'])
        result=dup['windows'][w]
        keep={identity(r):r['n'] for r in rows if identity(r) not in removed}
        for setting in ('no_shared_files','no_repeated_traces'):
            subset=result[setting]
            check(subset['cells'],subset['summary'])
            assert {identity(r) for r in subset['cells']}==set(keep)
            assert all(r['n']<=keep[identity(r)] for r in subset['cells'])
            drop=subset['removed']
            assert drop['rows_in_shared_files']==expected-sum(keep.values())
            dropped=expected-sum(r['n'] for r in subset['cells'])
            assert dropped==drop['rows_in_shared_files']+drop['remaining_repeated_rows']
            if setting=='no_repeated_traces':
                assert dropped==result['repeated_trace_rows']
        print(w,'verified',files,'files',expected,'rows')
        for m in (30,100,250,500,1000):
            eligible=[r for r in rows if r['n']>=m]
            values=[rms(r['methods'][k]['subsets'][str(m)] for r in eligible) for k in METHODS]
            print(m,len(eligible),*(f'{v:.3f}' for v in values))


if __name__=='__main__':
    verify()

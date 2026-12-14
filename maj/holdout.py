"""External fixed-policy replays. Run one of --source {trace,lite} per process.
See holdout_protocol.md and holdout.md. Outputs contain no answer text.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path
import warnings
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from . import data, check_upstream, compare_audit, screen, score
from .open_baseline import Engine, full_score

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'maj/holdout_protocol.md'
SOURCES = ROOT/'maj/holdout_sources.json'
RULES = ('asc90','asc95','f2r')
METHODS = ('combined','raw',*RULES)
SEED = 471133
URL = ('https://files.pythonhosted.org/packages/67/c3/868ec3c665518741a03ce4759187bc9e287246a027865defe042bf9db237/'
       'evalscope-1.8.1-py3-none-any.whl')
DIGEST = '0bbbd2302d038b2c3a95cad2c4b20b93cc4ca911dc7b0033060c551a22cbab8f'


def option_parser(args):
    """Execute only the label-matching utility from the pinned EvalScope wheel."""
    path,_=data.fetch(args.data/'holdout/evalscope.whl',URL,3996834,DIGEST,args.offline)
    module='evalscope/benchmarks/super_gpqa/utils.py'
    namespace={}
    with ZipFile(path) as pkg, warnings.catch_warnings():
        warnings.simplefilter('ignore',SyntaxWarning)
        exec(compile(pkg.read(module),module,'exec'),namespace)
    return namespace['extract_option_labels']


def source_files(args):
    manifest=json.loads(SOURCES.read_bytes())[args.source]
    def load(key):
        url=f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/{key}"
        mirror=args.cache/'phase5/blind'/key if args.cache and args.source=='trace' else None
        path,_=data.fetch(args.data/'holdout'/args.source/key,url,*manifest['files'][key],args.offline,mirror)
        return path
    with ThreadPoolExecutor(max_workers=8) as workers:
        paths=list(workers.map(load,sorted(manifest['files'])))
    groups=defaultdict(list)
    for p in paths:
        key=(p.stem,p.parent.name) if args.source=='trace' else (p.parent.name,'super_gpqa')
        groups[key].append(p)
    return sorted(groups.items())


def atom(s):
    x=(s or '').strip()
    return x if x and x!='NotFound' else None


def label(s,is_list):
    key=atom(s)
    if key is None or not is_list:
        return key
    return tuple(sorted({atom(x) for x in json.loads(key) if atom(x)})) or None


def read(paths,task,model,parse):
    """Only answer equality and published rule grades participate in the policy."""
    lite=task=='super_gpqa'
    ans_name='evalscope_extracted_answer' if lite else 'extracted_answer'
    grade_name='evalscope_is_correct' if lite else 'is_correct'
    cols=['model','model_key','task','seed','sampling','prompt','ground_truth','data_id',
          'num_completion_tokens','tokens','finish_reason',ans_name,grade_name]
    cols+=(['uuid','field','text','grader_id'] if lite else ['extracted_answer_is_list'])
    audit=Counter()
    bank={}
    identity={}
    ids=set()
    field=Counter()
    for path in paths:
        tab=pq.read_table(path,columns=cols,use_threads=False)
        assert len(tab)==(8000 if lite else 2400)
        for k,v in [('task',task),('model_key',model)]:
            assert tab[k].unique().to_pylist()==[v]
        if lite:
            assert tab['grader_id'].unique().to_pylist()==['evalscope-1.8.1-super-gpqa-rule-v1']
        seeds=tab['seed'].to_numpy()
        shift=0 if lite else 1234
        assert np.array_equal(seeds,np.tile(np.arange(shift,shift+80),len(tab)//80))
        sampling=tab['sampling'].combine_chunks()
        assert np.array_equal(seeds,sampling.field('seed').to_numpy())
        assert (sampling.field('n').to_numpy()==1).all()
        tokens=tab['num_completion_tokens'].to_numpy()
        assert np.all((tokens>=0)&(tokens<=sampling.field('max_tokens').to_numpy()))
        audit['zero_bill_slots']+=int((tokens==0).sum())
        stats=tab['tokens'].combine_chunks()
        avg=stats.field('completion_avg_logprob').to_numpy()
        total=stats.field('completion_sum_logprob').to_numpy()
        good=np.isfinite(avg)&np.isfinite(total)
        audit['missing_length_check']+=int((~good).sum())
        np.testing.assert_allclose((avg*tokens)[good],total[good],rtol=2e-8,atol=1e-9)
        grades=tab[grade_name].to_pylist()
        assert set(grades)<={0,1}
        ans=tab[ans_name].to_pylist()
        listed=[False]*len(tab) if lite else tab['extracted_answer_is_list'].to_pylist()
        reasons=tab['finish_reason'].to_pylist()
        assert set(reasons)<={'abort','length','stop'}
        for i in range(0,len(tab),80):
            sli=slice(i,i+80)
            def one(name):
                values=tab[name].slice(i,80).unique().to_pylist()
                assert len(values)==1
                return values[0]
            key=one('uuid') if lite else str(one('data_id'))
            ref=one('ground_truth')
            assert key not in identity
            identity[key]=(sha256(one('prompt').encode()).hexdigest(),ref)
            ids.add(one('data_id'))
            answers=[label(x,y) for x,y in zip(ans[sli],listed[sli],strict=True)]
            if lite:
                field[one('field')]+=1
                assert len(ref)==1 and ref in 'ABCDEFGHIJ'
                # First seed of every question. Content fallback requires the original choices.
                got=parse(tab['text'][i].as_py(),'ABCDEFGHIJ')
                audit['evalscope_calls']+=1
                audit['evalscope_label_mismatch']+=int(got is not None and got!=answers[0])
                audit['evalscope_fallback_needed']+=int(got is None)
                audit['evalscope_nonempty_when_fallback']+=int(got is None and answers[0] is not None)
            labels={}
            rows=[]
            for j,a in enumerate(answers,i):
                grade=grades[j]
                t=int(tokens[j])
                stop=reasons[j]=='stop'
                audit['slots']+=1
                audit['tokens']+=t
                audit[reasons[j]]+=1
                audit['nonstop_tokens']+=t*(not stop)
                audit['nonstop_voting']+=int(not stop and a is not None)
                audit['missing']+=int(a is None)
                audit['missing_tokens']+=int(a is None)*t
                audit['missing_positive']+=int(a is None)*grade
                g=-1 if a is None else labels.setdefault(a,len(labels))
                exact=None
                if lite:
                    upper=(a or '').upper()
                    valid=len(upper)==1 and upper in 'ABCDEFGHIJ'
                    audit['nonletter']+=int(a is not None and not valid)
                    audit['lowercase']+=int(valid and a!=upper)
                    audit['literal_grade_disagreement']+=int((a==ref)!=grade)
                    audit['upper_grade_disagreement']+=int((upper==ref)!=grade)
                    exact=(ord(upper)-65 if valid else -1,int(upper==ref),t)
                rows.append(((g,grade if g>=0 else 0,t),stop,exact))
            bank[key]=rows
    assert len(bank)==(3600 if lite else 30)
    if lite:
        assert len(field)==72 and set(field.values())=={50}
    audit['distinct_local_ids']=len(ids)
    audit['distinct_questions']=len(bank)
    return bank,identity,audit


def moments(panel,corrected):
    b=panel.bias
    q=1-panel.early
    if corrected:
        assert q or not b
        var=panel.risk+(b*b/q if q else 0)
        b=0
    else:
        var=panel.risk-b*b
    return float(b),float(var),float(panel.tokens)


def evaluate(rows,engine,rng,inspect):
    g,y,t=zip(*rows)
    p=screen.design(g,y,t,16,'combined')
    assert full_score(rows)==float(p.target)
    if inspect:
        # Independent combinatorial counts and direct upstream prefix checks.
        full,early,positive,calls,bill,value=compare_audit.alternate(g,y,t,False)
        assert (full,early,positive,calls,bill)==(p.target,p.early,p.bias+p.early*p.target,p.calls,p.tokens)
        assert value is None or value==p.complete(0)
        perm=[rows[i] for i in rng.permutation(32)]
        output=engine.run('combined',iter(perm).__next__)
        direct=screen.run(iter(perm).__next__)
        assert direct==(output.score,output.calls,output.tokens,output.calls<32)
        for rule in RULES:
            oracle=engine.repeat.get(rule) or engine.adaptive[rule]
            check_upstream.verify_stream(perm,rule,oracle,rng)
    metrics={'combined':moments(p,True),'raw':moments(p,False)}
    for rule in RULES:
        other=score.panel(g,y,t,rule)
        assert other.target==p.target
        metrics[rule]=moments(other,False)
    q=1-p.early
    stats=(float(p.target),float(q),float(p.bias),float(p.risk),float(p.bias**2/q if q else 0),
           float(p.tokens),sum(t))
    return float(p.target),metrics,stats


def cell(items,model,task,offset,group,bill):
    n=len(items)
    result=dict(model=model,task=task,start=offset,group=group,size=n,full_tokens=bill,
                target_pct=100*fsum(x[0] for x in items)/n,methods={})
    for key in METHODS:
        b,v,c=(fsum(col) for col in zip(*(x[1][key] for x in items)))
        result['methods'][key]=dict(bias_pp=100*b/n,rmse_pp=100*sqrt(v+b*b)/n,
                                    saving_pct=100*(1-c/bill))
    return result


def summary(cells):
    out={'conditions':len(cells),'methods':{}}
    for key in METHODS:
        ms=[r['methods'][key] for r in cells]
        out['methods'][key]=dict(saving_pct=fsum(x['saving_pct'] for x in ms)/len(ms),
            rmse_pp=sqrt(fsum(x['rmse_pp']**2 for x in ms)/len(ms)),
            mean_abs_bias_pp=fsum(abs(x['bias_pp']) for x in ms)/len(ms),
            passed=sum(x['saving_pct']>=25 and x['rmse_pp']<=.5 for x in ms))
    diffs=[r['methods']['combined']['rmse_pp']-r['methods']['raw']['rmse_pp'] for r in cells]
    out.update(lower=sum(x<-1e-10 for x in diffs),higher=sum(x>1e-10 for x in diffs),
               tied=sum(abs(x)<=1e-10 for x in diffs))
    return out


def size_diagnostic(items):
    from . import size_effect
    rows=np.asarray([x[2] for x in items])
    out=size_effect.analyze(rows)
    n=len(rows)
    _,_,b,r,u,_,_=rows.T
    for m in (30,n):
        direct=(r.mean()+(m-1)*out['pair'])/m
        check=(r-b*b).mean()/m + b.mean()**2 + b.var(ddof=1)*(1/m-1/n)
        assert abs(check-direct)<1.e-14
        out['subsets'][m]=dict(raw=100*sqrt(direct),corrected=100*sqrt((r+u).mean()/m))
    for name,key in [('raw','raw'),('corrected','combined')]:
        bsum=fsum(x[1][key][0] for x in items)
        vsum=fsum(x[1][key][1] for x in items)
        assert abs(out['subsets'][n][name]-100*sqrt(vsum+bsum**2)/n)<1.e-10
    return out


def main(args):
    assert __debug__, 'Run with assertions enabled'
    files=source_files(args)
    engine=Engine(args.data,args.cache,args.offline)
    rng=np.random.default_rng(SEED)
    lite=args.source=='lite'
    parse=option_parser(args) if lite else None
    size=500 if lite else 30
    versions=['published','finished']+(['uppercase_exact'] if lite else [])
    out=dict(source=args.source,protocol_sha256=data.digest(PLAN),sources_sha256=data.digest(SOURCES),
             audit_seed=SEED,audit={},conditions={v:[] for v in versions})
    if lite:
        out.update(evalscope_wheel=URL,evalscope_sha256=DIGEST,size_diagnostic={},
                   addendum_sha256=data.digest(ROOT/'maj/holdout_addendum.md'))
    reference={}
    for (model,task),paths in files:
        bank,identity,audit=read(paths,task,model,parse)
        ref=reference.setdefault(task,identity)
        assert set(identity)==set(ref)
        audit['different_prompts_from_first_config']=sum(identity[k][0]!=ref[k][0] for k in ref)
        audit['different_gold_from_first_config']=sum(identity[k][1]!=ref[k][1] for k in ref)
        ids=sorted(bank,key=(lambda x:sha256(x.encode()).hexdigest()) if lite else int)
        n=len(ids)//size*size
        if lite:
            out['unused_uuids']=ids[n:]
            out['order_sha256']=sha256('\n'.join(ids).encode()).hexdigest()
        for offset in (0,32):
            pooled=[]
            for first in range(0,n,size):
                by_key=defaultdict(list)
                bill=0
                for j,key in enumerate(ids[first:first+size]):
                    panel=bank[key][offset:offset+32]
                    rows=[x[0] for x in panel]
                    bill+=sum(x[2] for x in rows)
                    valid={(v,g) for v,g,t in rows if v>=0}
                    audit['grade_conflict_panels']+=int(len(valid)!=len({v for v,_ in valid}))
                    check=(j%10==0)
                    audit['independent_panel_checks']+=int(check)
                    results={tuple(rows):evaluate(rows,engine,rng,check)}
                    variants=dict(published=rows,
                        finished=[r if stop else (-1,0,r[2]) for r,stop,_ in panel],
                        uppercase_exact=[x[2] for x in panel])
                    for v in versions:
                        other=tuple(variants[v])
                        if other not in results:
                            results[other]=evaluate(other,engine,rng,False)
                        by_key[v].append(results[other])
                for v in versions:
                    out['conditions'][v].append(cell(by_key[v],model,task,offset,first//size,bill))
                pooled.extend(by_key['published'])
            if lite:
                diag=size_diagnostic(pooled)
                out['size_diagnostic'][model+'/'+str(offset)]=diag
                print(model,offset,diag['subsets'][3500],diag['crossover'],flush=True)
        out['audit'][model+'/'+task]=dict(audit)
        print(model,task,'done',flush=True)
    out['audit_totals']=dict(sum((Counter(x) for x in out['audit'].values()),Counter()))
    out['summaries']={}
    for v,cells in out['conditions'].items():
        overall=summary(cells)
        out['summaries'][v]={'overall':overall}
        for k in ('model','task'):
            out['summaries'][v][k]={s:summary([x for x in cells if x[k]==s]) for s in sorted({x[k] for x in cells})}
        print(v,overall,flush=True)
    dest=args.out or ROOT/'results/maj'/('holdout_'+args.source+'.json')
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',choices=['trace','lite'],required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--data',type=Path,default=data.DEFAULT)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--offline',action='store_true')
    main(parser.parse_args())

"""Generate data rows in the short-answer appendix from verified public summaries."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/maj'
TASKS={'nq':'NQ-Open','obqa':'OpenBookQA','squad':'SQuAD'}

def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())

def row(items):
    return ' & '.join(str(x) for x in items)+r' \\'

def error(x):
    return f"{x['rmse_pp']:.3f}".lstrip('0')

def percent(x):
    return f"{x:.2f}"

def table():
    control=read('fresh_controls')['datasets']
    base=[]
    extra=[]
    for suffix,model in [('','Qwen'),('_smol','SmolLM2')]:
        if suffix:
            base.append(r'\midrule')
            extra.append(r'\midrule')
        key='fresh_qa'+suffix
        for task,cell in read(key)['tasks'].items():
            d=cell['strict']
            m=d['methods']
            ctl=control[key]['tasks'][task]['methods']['veto4']
            base.append(row([model if task=='nq' else '',TASKS[task],percent(d['target_pct']),
                percent(100*d['invalid']/cell['slots']),percent(m['veto4']['saving_pct']),
                error(m['veto4_raw']),error(m['veto4']),error(ctl['srs']),error(ctl['fixed_oracle']['best']),
                percent(m['combined']['saving_pct']),error(m['combined_raw']),error(m['combined'])]))
        for task,cell in read('extra'+suffix)['tasks'].items():
            d=cell['strict']
            m=d['methods']
            for k,label in [('combined','16/32'),('veto4','Margin 4')]:
                f=cell['forecasts'][k]
                signs=['yes' if f[c]['adjust'] else 'no' for c in ('pairs','plugin')]
                before=k=='combined'
                extra.append(row([model if task=='nq' and before else '',TASKS[task] if before else '',
                    label,percent(d['target_pct']) if before else '',percent(m[k]['saving_pct']),
                    percent(f['net_saving_pct']),error(m[k+'_raw']),error(m[k]),*signs,
                    'yes' if f['heldout_gain_pp2']>0 else 'no']))
    for name,rows in [('pilot',base),('followup',extra)]:
        rows[-1]=rows[-1][:-2].rstrip()
        (HERE/(name+'_rows.tex')).write_text('\n'.join(rows)+'\n')

if __name__=='__main__':
    table()

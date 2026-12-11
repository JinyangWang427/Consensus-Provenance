"""Regenerate manuscript figures and tables from audited JSON outputs."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def data(n):return json.loads((ROOT/n).read_text())
a=data('results/audit.json')['cohorts'];theory=data('results/theory.json')
panel=data('confirmation/panel_size_results.json');maj=data('confirmation/majority_control_results.json')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
green='#087e72';navy='#163948';ochre='#b06830';gray='#85949a'
fig,ax=plt.subplots(figsize=(4.15,2.55),layout='constrained')
for i,(name,d) in enumerate([('CoVal','CoVal'),('INFINITY','INFINITY-ordinal')]):
 h=panel[d]['heldout'];mu=maj[d]
 vals=[mu['closest_minus_random3_all_pair_agreement'],h['five_minus_three_agreement']['value']]
 cis=[mu['prompt_bootstrap_CI'],h['five_minus_three_agreement']['bootstrap_CI']]
 for j,(v,c) in enumerate(zip(vals,cis)):
  y=2.15-1.27*i-.43*j
  ax.errorbar(v*100,y,xerr=np.array([[v-c[0]],[c[1]-v]])*100,fmt='o' if j==0 else 's',ms=5,capsize=2.5,color=[green,ochre][j])
ax.axvline(0,c=gray,linewidth=.8);ax.set_yticks([1.94,.66],['CoVal','INFINITY']);ax.set_ylim(.2,2.55)
ax.set_xlim(-9,4);ax.set_xlabel('Change in outside agreement (percentage points)')
ax.legend([Line2D([],[],marker='o',c=green,lw=0),Line2D([],[],marker='s',c=ochre,lw=0)],
          ['Decide every pair','Keep unanimous records'],frameon=False,loc='upper center',bbox_to_anchor=(.47,1.22),ncol=2,fontsize=8,handletextpad=.3)
fig.savefig(HERE/'figures'/'reversal.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(7.0,2.95),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
ax,ax2=axes
ns=[1,3,5,7,9];es=[100*theory['population'][str(n)]['radius'] for n in ns]
ax.semilogy(ns,es,'o-',color=green,lw=1.5,ms=5);ax.set_xticks(ns)
ax.set_xlabel('Voters per source panel');ax.set_ylabel('Worst-case population error (pp)')
ax.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100']);ax.grid(axis='y',alpha=.2);ax.set_title('Known count histogram',fontsize=10)
for n,e in zip(ns[1:-1],es[1:-1]):ax.annotate(f'{e:.2g}',(n,e),xytext=(2,7),textcoords='offset points',fontsize=8)
names=[('Reddit','reserved'),('CoVal','reserved'),('DICES-350','reserved'),('DICES-990','reserved'),('SummEval-4','crowd-to-expert')]
ax2.axvspan(-3,3,color='#dcece7');ax2.axvline(0,lw=.8,color=gray)
for i,(d,m) in enumerate(names):
 v=a[f'{d}/{m}/5']['methods']['minimax_counts'];p=v['error']*100;lo,hi=np.array(v['error_CI'])*100
 ax2.errorbar(p,len(names)-1-i,xerr=[[p-lo],[hi-p]],fmt='o',capsize=2.5,color=ochre if 'Summ' in d else navy,ms=4.7)
ax2.set_yticks(list(reversed(range(len(names)))),['Reddit','CoVal','DICES-350','DICES-990','SummEval']);ax2.set_ylim(-.65,4.65)
ax2.set_title('Held-out human pools',fontsize=10);ax2.set_xlabel('Forecast minus observed agreement (pp)')
fig.savefig(HERE/'figures'/'error.pdf',bbox_inches='tight');plt.close(fig)
lines=[]
for ds,m in names:
 s=a[f'{ds}/{m}/5'];methods=s['methods'];v=methods['minimax_counts'];lo,hi=np.array(v['error_CI'])*100
 err=[methods[n]['error']*100 for n in ['within_panel','leave_one_out','beta_binomial','minimax_counts']]
 lines.append(' & '.join([ds.replace('SummEval-4','SummEval'),str(s['test_prompts']),str(s['test_items']),f"{100*s['reference']:.2f}",*[f'{x:+.2f}' for x in err],f'[{lo:+.2f}, {hi:+.2f}]'])+r' \\')
(HERE/'rates.tex').write_text('\n'.join(lines+[r'\bottomrule'])+'\n')

graded=data('results/retained_judge_audit.json')
sealed=data('results/retained_judge_forecasts.json')
lines=[]
for fold in ('0','1'):
 for key,label in [('qwen','Qwen'),('sky','Skywork')]:
  rates=[graded[fold][key+'_'+name]['estimate'] for name in ('majority','raw_fraction','hidden_ballot','reserved')]
  lines.append(' & '.join([str(sealed[fold]['matched']),label,*[f'{100*v:.2f}' for v in rates]])+chr(92)*2)
(HERE/'retained_grades.tex').write_text('\n'.join(lines)+'\n')

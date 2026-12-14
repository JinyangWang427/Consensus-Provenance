"""Rebuild the vector figures directly from the archived scores."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[1]/'results/maj'
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
def read(name):
    return json.loads((RESULTS/(name+'.json')).read_text())
BLUE='#0072B2'
RED='#C04F0B'
GREEN='#00765C'
INK='#192E41'
GREY='#546A7D'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.4,'text.color':INK,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#91A2AE',
 'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'xtick.major.size':2.5,
 'ytick.major.size':2.5,'axes.axisbelow':True,'legend.frameon':False,'axes.linewidth':.65})
def save(f,name):
    f.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.02,
              metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)
def toy():
    fig,ax=plt.subplots(figsize=(3.16,1.66))
    ax.set(xlim=(0,10),ylim=(0,5.45))
    ax.axis('off')
    for x,label in [(0,'Pair'),(3.48,'Chance'),(6.16,'Raw'),(8.62,'Adjusted')]:
        ax.text(x if x else .02,4.98,label,ha='center' if x else 'left',weight='bold',fontsize=8)
    for k,(a,b,p,raw,adj) in enumerate([('A','A','3/10','1','1'),('B','B','1/10','0','0'),
                                          ('A','B','6/10','1','7/6')]):
        y=4-k*1.04
        for j,c in enumerate((a,b)):
            x=.46+j*.94
            color=BLUE if c=='A' else RED
            ax.add_patch(FancyBboxPatch((x-.36,y-.35),.72,.7,boxstyle='round,pad=.02,rounding_size=.10',
                           edgecolor=color,facecolor=color,alpha=.12))
            ax.text(x,y,c,ha='center',va='center',weight='bold',color=color)
        for x,v in ((3.48,p),(6.16,raw),(8.62,adj)):
            ax.text(x,y,v,va='center',ha='center',color=GREEN if v=='7/6' else INK,weight='bold' if v=='7/6' else 'normal')
        if k==2:
            ax.text(.92,y-.56,'either order',ha='center',fontsize=6.6,color=GREY)
    for y in (4.63,.99):
        ax.axhline(y,color='#9BAEBA',lw=.65)
    for x,v in [(0,'Mean score'),(6.16,'0.90'),(8.62,'1.00')]:
        ax.text(x,.41,v,va='center',ha='center' if x else 'left',weight='bold',color=GREEN if x==8.62 else INK)
    save(fig,'mechanism')
def size():
    p=read('size_effect')['models']
    lite=read('holdout_lite')['size_diagnostic']
    f,axs=plt.subplots(1,2,figsize=(6.72,2.10))
    for i,(ax,label,bank,n) in enumerate(zip(axs,['PRICE','SuperGPQA'],
       [[b for z in p.values() for k,b in z.items() if k.endswith('_32')],list(lite.values())],[6000,3500])):
        r,u,pair=np.mean([[x['mean_R'],x['mean_penalty'],x['pair']] for x in bank],axis=0)
        x=np.geomspace(10,n,260)
        cross=1+u/pair
        print(label,'crossover',cross)
        ax.grid(axis='y',color='#DDE5EB',lw=.55)
        ax.axhline(1,color=INK,lw=.9,ls='--')
        for b in bank:
            ax.plot(x,np.sqrt((b['mean_R']+b['mean_penalty'])/(b['mean_R']+(x-1)*b['pair'])),
                    color='#ACBBC5',lw=.75)
        y=np.sqrt((r+u)/(r+(x-1)*pair))
        ax.plot(x,y,color=BLUE,lw=2.0)
        ax.scatter([cross],[1],s=28,color=RED,zorder=8,edgecolors='white',lw=.6)
        ax.annotate(f'{cross:,.0f}',(cross,1),xytext=(6,-15) if i==0 else (-28,-16),
                    textcoords='offset points',color=RED,weight='bold')
        ax.text(.02,.07,label,transform=ax.transAxes,weight='bold',color=INK)
        ax.set_xscale('log')
        ax.set(xlim=(10,n),ylim=(.05,1.24) if i==0 else (.52,1.37),xlabel='Questions in subset')
        ax.set_xticks([10,100,500,n],['10','100','500',f'{n:,}'])
        ax.minorticks_off()
        ax.set_yticks([.25,.50,.75,1.,1.2] if i==0 else [.6,.8,1,1.2])
    axs[0].set_ylabel('RMSE ratio  (adjusted / raw)')
    f.subplots_adjust(wspace=.26)
    save(f,'size')
def paired():
    p=read('size_effect')['models']
    pp=[(r['raw'],r['corrected']) for model in p.values() for k,v in model.items()
        if k.endswith('_32') for r in v['blocks']]
    def values(s):
        return [(x['methods']['raw']['rmse_pp'],x['methods']['combined']['rmse_pp'])
          for x in read('holdout_'+s)['conditions']['published']]
    f,axs=plt.subplots(1,3,figsize=(6.65,1.83))
    for i,(ax,label,xy) in enumerate(zip(axs,['PRICE · 500','SuperGPQA · 500','Contests · 30'],[pp,values('lite'),values('trace')])):
        a,b=np.asarray(xy).T
        l=max(a.max(),b.max())*1.07
        lo=0 if i==2 else min(a.min(),b.min())*.85
        ax.plot([lo,l],[lo,l],lw=.85,color='#5E7585',ls='--')
        plus=b<a
        for keep,c,m in [(plus,BLUE,'o'),(~plus,RED,'^')]:
            ax.scatter(a[keep],b[keep],s=14,alpha=.77,c=c,marker=m,lw=.3,edgecolors='white',clip_on=False)
        ax.set(xlim=(lo,l),ylim=(lo,l),xlabel='Raw RMSE (pp)')
        ax.text(.04,.93,label,transform=ax.transAxes,va='top',weight='bold',fontsize=8)
        ax.text(.97,.04,f'{plus.sum()}/{len(a)} lower',transform=ax.transAxes,ha='right',color=BLUE,fontsize=7.7)
        ax.grid(lw=.4,color='#DFE7ED')
    axs[0].set_ylabel('Adjusted RMSE (pp)')
    f.subplots_adjust(wspace=.27)
    save(f,'paired')
if __name__=='__main__':
    toy()
    size()
    paired()

"""Introductory figure for the full-retention, post hoc diagnostic."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def rejections(path, output):
    data=json.loads(path.read_text())['cohorts']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.34,1.88))
    fig.subplots_adjust(left=.365,bottom=.214,right=.986,top=.995)
    ax.set(xlim=(0,11.55),ylim=(-.56,7.49),xticks=[0,2,4,6,8,10])
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e0e4e6',lw=.45)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x',labelsize=7.4,length=0,pad=2)
    ax.set_xlabel('Both new voters oppose the winner (%)',labelpad=2.2,fontsize=8)
    ax.xaxis.set_label_coords(.235,-.142,transform=ax.transAxes)
    ax.set_yticks([])
    for dataset,y,caption in [('Reddit/official/validation',6,'Reddit summaries'),
                              ('Wikimedia/all',2,'Wikipedia comments')]:
        r=data[dataset]['full']
        ax.text(-6.49,y+1.05,caption,fontsize=8.3,color='#182733',weight='bold',va='center')
        for i,(label,value,col) in enumerate([
            ('Squared mean',r['squared_mean'],'#9ca9b4'),
            ('From margins',r['iid']['predicted'][2],'#007a72'),
            ('Observed',r['observed'][2],'#253855')]):
            ax.text(-.29,y-i,label,fontsize=7.65,va='center',ha='right')
            ax.barh(y-i,value*100,height=.68,color=col)
            ax.text(value*100+.16,y-i,f'{100*value:.2f}',color='#182733',va='center',fontsize=7.6)
    fig.savefig(output,metadata={'CreationDate':None})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'results/opposition.json')
    p.add_argument('--figure',type=Path,default=ROOT/'paper/figures/rejection.pdf')
    args=p.parse_args()
    rejections(args.input,args.figure)

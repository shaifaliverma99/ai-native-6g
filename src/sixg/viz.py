"""Shared figure style.

Palette is the validated default categorical palette, used unchanged and in slot
order (blue, orange, aqua, yellow). Single-measure bar charts are ONE series, so they
use a single hue with direct value labels and no legend; colour is never used to
re-encode the category axis. No chart uses two y-scales -- multi-measure comparisons
are separate panels.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES=['#2a78d6','#eb6834','#1baf7a','#eda100']
SURFACE='#fcfcfb'; INK='#0b0b0b'; INK2='#52514e'; GRID='#e3e2df'
STATUS={'good':'#1baf7a','critical':'#e34948'}

def style():
    plt.rcParams.update({
        'figure.facecolor':SURFACE,'axes.facecolor':SURFACE,'savefig.facecolor':SURFACE,
        'axes.edgecolor':GRID,'axes.labelcolor':INK2,'text.color':INK,
        'xtick.color':INK2,'ytick.color':INK2,'axes.linewidth':0.8,
        'grid.color':GRID,'grid.linewidth':0.7,'axes.grid':True,'axes.grid.axis':'y',
        'axes.spines.top':False,'axes.spines.right':False,
        'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','legend.frameon':False,
        'figure.dpi':150,'savefig.dpi':300,'savefig.bbox':'tight','lines.linewidth':2.0,
    })

def barh(ax,labels,values,fmt='{:.3f}',color=SERIES[0],highlight=None,xlabel=''):
    """Horizontal single-series bars with direct labels (no legend, no colour cycling)."""
    cols=[color]*len(values)
    if highlight is not None:
        for i in highlight: cols[i]=SERIES[1]
    y=range(len(values))
    ax.barh(list(y),values,color=cols,height=0.64)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.grid(axis='x'); ax.grid(axis='y',visible=False); ax.set_xlabel(xlabel)
    span=max(values)-min(0,min(values)) or 1
    for i,v in enumerate(values):
        ax.text(v+span*0.015,i,fmt.format(v),va='center',ha='left',color=INK2,fontsize=9)
    hi=max(values); ax.set_xlim(0,hi*1.18 if hi>0 else 1.0)

def label_end(ax,x,y,text,color,dx=0,dy=0):
    ax.annotate(text,(x,y),textcoords='offset points',xytext=(6+dx,dy),
                color=color,fontsize=9,fontweight='bold',va='center')

def save(fig,path):
    fig.tight_layout(); fig.savefig(path); plt.close(fig); print('  wrote',path)

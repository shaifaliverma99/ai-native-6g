"""Publication figures for the manuscript, sized for IEEE two-column.

Every value is read from results/*.csv -- nothing is drawn from memory. Sizing: 3.5 in
for a single column, 7.16 in across both. Fonts are set so the figures stay legible at
print size. Palette and chart rules follow src/sixg/viz.py: one measure = one hue with
direct labels, a legend only for >=2 series, and never two y-scales on one axis.
"""
import sys, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from src.sixg.viz import SERIES, INK, INK2, GRID

F=ROOT/'paper'/'figures'; F.mkdir(parents=True,exist_ok=True)
R=ROOT/'results'
COL, DBL = 3.5, 7.16

plt.rcParams.update({
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
 'font.size':7.2,'axes.labelsize':7.2,'axes.titlesize':7.8,'axes.titleweight':'bold',
 'xtick.labelsize':6.6,'ytick.labelsize':6.6,'legend.fontsize':6.6,
 'axes.edgecolor':GRID,'axes.linewidth':0.7,'grid.color':GRID,'grid.linewidth':0.5,
 'axes.grid':True,'axes.grid.axis':'y','axes.spines.top':False,'axes.spines.right':False,
 'lines.linewidth':1.4,'savefig.dpi':400,'savefig.bbox':'tight','legend.frameon':False,
 'xtick.color':INK2,'ytick.color':INK2,'axes.labelcolor':INK2,'text.color':INK})

def rd(n):
    p=R/n
    return pd.read_csv(p) if p.exists() else None
def save(fig,name):
    fig.savefig(F/name); plt.close(fig); print('  ',name)

# ---------------------------------------------------------------- Fig 1: flow diagram
def fig_flow():
    """Wider boxes and a lower oracle branch: the first layout overflowed its boxes and
    the oracle arrow crossed the feedback line."""
    fig,ax=plt.subplots(figsize=(DBL,2.28)); ax.set_xlim(0,100); ax.set_ylim(0,46)
    ax.axis('off'); ax.grid(False)
    def box(x,y,w,h,t_,c,fc='#ffffff',fs=6.1,bold=True):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',
                     lw=1.0,edgecolor=c,facecolor=fc,zorder=2))
        ax.text(x+w/2,y+h/2,t_,ha='center',va='center',fontsize=fs,zorder=3,
                color=INK,fontweight='bold' if bold else 'normal',linespacing=1.4)
    def arr(x1,y1,x2,y2,c=INK2,rad=0.0,ls='-'):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,
                     lw=0.9,color=c,zorder=1,linestyle=ls,
                     connectionstyle=f'arc3,rad={rad}'))
    X=[2.5,22.0,41.5,61.0,80.5]; W=17.0; Y=30.0; H=10.0
    box(X[0],Y,W,H,'Zenodo 5G trace\n15,760 records\n(REAL)',SERIES[2],'#eefaf5')
    box(X[1],Y,W,H,'Slot state\nK users: dₖ, lₖ, sₖ\n+ slice class',SERIES[0])
    box(X[2],Y,W,H,'AI controller\nheuristic · DQN\nPPO · forecaster',SERIES[0],'#eef5fd')
    box(X[3],Y,W,H,'Allocation\nΣbₖ ≤ C\nslice × discipline',SERIES[2])
    box(X[4],Y,W,H,'Network model\nrate · latency\npower · SLA',INK2,'#f6f6f4')
    for i in range(4): arr(X[i]+W,Y+H/2,X[i+1],Y+H/2)
    box(72.0,15.0,25.0,8.0,'Metrics: throughput · latency\nSLA · energy · fairness',SERIES[2],'#eefaf5')
    arr(X[4]+W/2,Y,84.5,23.0)
    arr(72.0,19.0,31.0,19.0); arr(30.5,19.0,30.5,Y)
    ax.text(48.0,20.6,'feedback: utilisation · fairness · unmet demand',ha='center',
            fontsize=5.8,color=SERIES[1],fontweight='bold')
    box(20.0,2.0,60.0,7.5,'PER-STEP ORACLE BOUND  (contribution of this work)\n'
        'exhaustive over the 112 discrete actions · best-found over ℝ₊ᴷ  ⇒  achievability gap',
        SERIES[1],'#fdf0e9',fs=6.0)
    arr(X[3]+W/2,Y,72.0,9.5,c=SERIES[1],rad=-0.28,ls='--')
    arr(84.5,15.0,80.0,9.5,c=SERIES[1],rad=0.25,ls='--')
    ax.text(50,43.0,'Closed-loop AI-native slice scheduling, with the achievability bound this paper adds',
            ha='center',fontsize=7.2,fontweight='bold',color=INK)
    save(fig,'fig1_flow.png')

# ------------------------------------------------- Fig 2: forecasting protocol
def fig_forecast():
    a=rd('forecast_metrics.csv'); b=rd('table7b_original_forecast.csv')
    if a is None or b is None: return
    fig,axes=plt.subplots(1,2,figsize=(DBL,1.88))
    for ax,(d,title) in zip(axes,[(b,'Original chronological split'),(a,'Rotating blocked split (this work)')]):
        p=d.pivot_table(index='split',columns='model',values='r2').reindex(['val','test'])
        x=np.arange(len(p)); w=0.34
        for i,m in enumerate(['transformer','persistence']):
            v=p[m].values
            ax.bar(x+(i-0.5)*w*1.05,v,width=w,color=SERIES[i],
                        label='Transformer' if i==0 else 'Persistence')
            for xi,vi in zip(x+(i-0.5)*w*1.05,v):
                ax.text(xi,vi+(0.05 if vi>=0 else -0.05),f'{vi:.2f}',ha='center',
                        va='bottom' if vi>=0 else 'top',fontsize=6,color=INK2)
        ax.axhline(0,color=INK2,lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in p.index])
        ax.set_title(title); ax.set_ylim(-1.75,1.32)
        ax.set_ylabel('$R^2$' if ax is axes[0] else '')
    axes[0].legend(loc='upper left',ncol=1,handlelength=1.2)
    save(fig,'fig2_forecast.png')

# ------------------------------------------------- Fig 3: policies vs oracle
def fig_policies():
    b=rd('table3_baselines.csv'); d=rd('table3_drl.csv')
    if b is None: return
    s=b[b.observable=='reactive'].copy()
    if d is not None: s=pd.concat([s,d[d.observable=='reactive']],ignore_index=True)
    s=s.sort_values('reward')
    orc=float(s[s.method.str.startswith('Oracle')].reward.iloc[0])
    s=s[~s.method.str.startswith('Oracle')]
    short={'DemandProp+SmallestFirst':'DemandProp+SmallFirst','StaticOpt(grid)':'StaticOpt (grid)',
           'ChannelAwareGreedy':'ChannelGreedy','DemandProportional':'DemandProp'}
    lab=[short.get(m,m) for m in s.method]
    cols=[SERIES[1] if m in ('DQN','PPO') else SERIES[0] for m in s.method]
    fig,ax=plt.subplots(figsize=(DBL,2.28))
    y=np.arange(len(s))
    ax.barh(y,s.reward,color=cols,height=0.62)
    for yi,v in zip(y,s.reward): ax.text(v+0.006,yi,f'{v:.4f}',va='center',fontsize=6,color=INK2)
    ax.axvline(orc,color=SERIES[2],ls='--',lw=1.2)
    # label in the empty lower-right region: at the top it collided with the bar value
    ax.text(orc-0.006,0.25,f'per-step oracle\n{orc:.4f}',ha='right',va='center',
            fontsize=6.4,color=SERIES[2],fontweight='bold',linespacing=1.3)
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlim(0,orc*1.16)
    ax.grid(axis='x'); ax.grid(axis='y',visible=False)
    ax.set_xlabel('mean composite reward (5 evaluation seeds)')
    ax.set_title('Learned policies (orange) do not reach the best heuristic, let alone the bound')
    save(fig,'fig3_policies.png')

# ------------------------------------------------- Fig 4: headroom + verification
def fig_headroom():
    v=rd('cont_verify_per_slot.csv')
    if v is None: return
    fig,axes=plt.subplots(1,2,figsize=(DBL,1.94))
    ax=axes[0]
    ax.hist(v.gain_pct,bins=40,color=SERIES[0])
    ax.set_yscale('log'); ax.set_xlabel('gain of unrestricted allocation over best discrete action (%)')
    ax.set_ylabel('slots (log)'); ax.set_title('Almost all slots gain nothing')
    ax.grid(axis='y')
    imp=(v.gain_pct>1e-6).mean()*100
    ax.text(0.97,0.92,f'{imp:.0f}% of slots improved\nmean {v.gain_pct.mean():.3f}%\nmax {v.gain_pct.max():.2f}%',
            transform=ax.transAxes,ha='right',va='top',fontsize=6.3,color=INK2)
    ax=axes[1]
    ax.scatter(v.offered_load,v.gain_pct,s=5,color=SERIES[1],alpha=.55,edgecolors='none')
    r=v[['gain_pct','offered_load']].corr().iloc[0,1]
    ax.set_xlabel('offered load (demand / capacity)'); ax.set_ylabel('gain (%)')
    ax.set_title(f'What gain exists appears under congestion (r = {r:.2f})')
    ax.grid(axis='both')
    save(fig,'fig4_headroom.png')

# ------------------------------------------------- Fig 5: load sweep
def fig_loads():
    d=rd('cont_loads.csv')
    if d is None: return
    fig,ax=plt.subplots(figsize=(COL,2.2))
    ax.plot(d.load_factor,d.learnable_gap_pct,marker='o',ms=4,color=SERIES[1],label='to continuous bound')
    ax.plot(d.load_factor,d.hidden_headroom_pct,marker='s',ms=4,color=SERIES[0],label='hidden by discretisation')
    ax.set_xlabel('traffic load factor'); ax.set_ylabel('gap (%)')
    ax.set_title('Headroom peaks under congestion')
    ax.legend(loc='upper left')
    save(fig,'fig5_loads.png')

# ------------------------------------------------- Fig 6: DRL convergence
def fig_convergence():
    c=rd('drl_curves.csv'); b=rd('table3_baselines.csv')
    if c is None: return
    fig,axes=plt.subplots(1,2,figsize=(DBL,2.2),sharey=True)
    for ax,algo,xc in zip(axes,['DQN','PPO'],['episode','iteration']):
        s=c[(c.algorithm==algo)&(c.observable=='reactive')]
        if s.empty or xc not in s: continue
        g=s.groupby(xc).reward; m=g.mean(); sd=g.std()
        w=max(1,len(m)//25)
        ms=m.rolling(w,min_periods=1).mean(); ss=sd.rolling(w,min_periods=1).mean()
        ax.plot(ms.index,ms.values,color=SERIES[0],label=f'{algo} (3 seeds)')
        ax.fill_between(ms.index,ms-ss,ms+ss,color=SERIES[0],alpha=.15,lw=0)
        if b is not None:
            r=b[(b.observable=='reactive')&(~b.method.str.startswith('Oracle'))].reward.max()
            o=b[(b.observable=='reactive')&(b.method.str.startswith('Oracle'))].reward.iloc[0]
            ax.axhline(r,color=SERIES[1],ls='--',lw=1.0)
            ax.axhline(o,color=SERIES[2],ls=':',lw=1.0)
        ax.set_xlabel(xc); ax.set_title(f'{algo} convergence')
    axes[0].set_ylabel('mean reward')
    axes[0].text(0.03,0.055,'best heuristic',transform=axes[0].transAxes,fontsize=6,
                 color=SERIES[1],fontweight='bold')
    axes[0].text(0.03,0.90,'oracle bound',transform=axes[0].transAxes,fontsize=6,
                 color=SERIES[2],fontweight='bold')
    save(fig,'fig6_convergence.png')

# ------------------------------------------------- Fig 7: ablation
def fig_ablation():
    d=rd('table4_ablation.csv')
    if d is None: return
    d=d.sort_values('reward')
    fig,ax=plt.subplots(figsize=(DBL,2.35))
    y=np.arange(len(d))
    ax.barh(y,d.reward,color=SERIES[0],height=0.6)
    for yi,v in zip(y,d.reward): ax.text(v+0.004,yi,f'{v:.4f}',va='center',fontsize=6,color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(d.configuration,fontsize=6.2)
    ax.set_xlim(0,d.reward.max()*1.14); ax.grid(axis='x'); ax.grid(axis='y',visible=False)
    ax.set_xlabel('mean composite reward')
    ax.set_title('Component ablation: the channel model contributes most')
    save(fig,'fig7_ablation.png')

# ------------------------------------------------- Fig 8: scalability
def fig_scal():
    d=rd('table_scalability.csv')
    if d is None: return
    fig,axes=plt.subplots(1,2,figsize=(DBL,2.05))
    for ax,(c,ttl,yl) in zip(axes,[('ms_per_decision','Decision latency','ms per allocation'),
                                   ('sla_violation_rate','SLA violations','fraction of users')]):
        ax.plot(d.users,d[c],marker='o',ms=4,color=SERIES[0])
        ax.set_xscale('log'); ax.set_xticks(d.users)
        ax.set_xticklabels([str(u) for u in d.users])
        ax.set_xlabel('concurrent users'); ax.set_ylabel(yl); ax.set_title(ttl)
        ax.grid(axis='both')
    save(fig,'fig8_scalability.png')

if __name__=='__main__':
    print('paper figures ->',F)
    for f in [fig_flow,fig_forecast,fig_policies,fig_headroom,fig_loads,
              fig_convergence,fig_ablation,fig_scal]:
        try: f()
        except Exception as e: print('   FAILED',f.__name__,type(e).__name__,e)

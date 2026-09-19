"""Generate all publication figures from the CSVs written by run_all.py.
Every value plotted is read from a results CSV -- nothing is hard-coded."""
import sys, pathlib, numpy as np, pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
import matplotlib.pyplot as plt
from src.sixg.viz import style, barh, save, SERIES, INK2

R=ROOT/'results'; F=ROOT/'figures'; F.mkdir(exist_ok=True); style()
def read(n):
    p=R/n
    if not p.exists(): print('  SKIP (missing)',n); return None
    return pd.read_csv(p)

SHORT={'DemandProp+SmallestFirst':'DemandProp+SmallFirst','Oracle(upper bound)':'Oracle (bound)',
       'DemandProportional':'DemandProp','ChannelAwareGreedy':'ChannelGreedy','StaticOpt(grid)':'StaticOpt'}
def short(s): return SHORT.get(s,s)

# FIGURE 1 -- training / reward convergence
def fig1():
    d=read('drl_curves.csv')
    if d is None: return
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,algo,xcol in zip(axes,['DQN','PPO'],['episode','iteration']):
        s=d[d.algorithm==algo]
        if s.empty or xcol not in s: continue
        for i,mode in enumerate(sorted(s.observable.unique())):
            g=s[s.observable==mode].groupby(xcol).reward
            m,sd=g.mean(),g.std()
            w=max(1,len(m)//40); m=m.rolling(w,min_periods=1).mean(); sd=sd.rolling(w,min_periods=1).mean()
            ax.plot(m.index,m.values,color=SERIES[i],label=f'{mode}')
            ax.fill_between(m.index,m-sd,m+sd,color=SERIES[i],alpha=0.13,linewidth=0)
            ax.plot(m.index[-1],m.values[-1],'o',color=SERIES[i],ms=5)
        ax.set_title(f'{algo} convergence'); ax.set_xlabel(xcol); ax.legend(title='observability')
    axes[0].set_ylabel('mean reward per step')
    b=read('table3_baselines.csv')
    if b is not None:
        ref=b[(b.method=='DemandProp+MaxCI')&(b.observable=='reactive')].reward
        if len(ref):
            for ax in axes:
                ax.axhline(ref.iloc[0],color=INK2,ls='--',lw=1.2)
                ax.annotate('best heuristic',(ax.get_xlim()[0],ref.iloc[0]),xytext=(4,4),
                            textcoords='offset points',color=INK2,fontsize=8)
    fig.suptitle('Figure 1  Reward convergence (mean +- s.d. over 3 seeds)',y=1.03,fontsize=12,fontweight='bold')
    save(fig,F/'fig1_reward_convergence.png')

# FIGURES 2-6 -- per-metric method comparison
def metric_figs():
    b=read('table3_baselines.csv'); dr=read('table3_drl.csv')
    if b is None: return
    d=b[b.observable=='reactive'].copy()
    if dr is not None: d=pd.concat([d,dr[dr.observable=='reactive']],ignore_index=True)
    d['label']=d.method.map(short)
    spec=[('fig2_throughput.png','Figure 2  Throughput by method','throughput_mbps','Mbps','{:,.0f}',False),
          ('fig3_latency.png','Figure 3  Mean latency by method','latency_ms','ms','{:.1f}',True),
          ('fig4_energy_efficiency.png','Figure 4  Energy efficiency by method','energy_eff_mbps_per_w','Mbps/W','{:.1f}',False),
          ('fig5_utilization.png','Figure 5  Capacity utilization by method','utilization','fraction of C','{:.3f}',False),
          ('fig6_sla.png','Figure 6  SLA violation rate by method','sla_violation_rate','fraction of users','{:.3f}',True)]
    for fn,title,col,xl,f,asc in spec:
        s=d.sort_values(col,ascending=asc)
        fig,ax=plt.subplots(figsize=(8,0.46*len(s)+1.6))
        hl=[i for i,m in enumerate(s.method) if m.startswith('Oracle')]
        barh(ax,list(s.label),list(s[col]),fmt=f,highlight=hl,xlabel=xl)
        ax.set_title(title)
        save(fig,F/fn)

# FIGURE 7 -- scalability
def fig7():
    d=read('table_scalability.csv')
    if d is None: return
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,(col,t,yl) in zip(axes,[('ms_per_decision','Decision latency','ms per allocation'),
                                   ('reward','Reward','mean reward'),
                                   ('sla_violation_rate','SLA violations','fraction')]):
        ax.plot(d.users,d[col],color=SERIES[0],marker='o',ms=6)
        ax.set_xscale('log'); ax.set_xticks(d.users); ax.set_xticklabels(d.users)
        ax.set_title(t); ax.set_xlabel('concurrent users'); ax.set_ylabel(yl)
        ax.annotate(f'{d[col].iloc[-1]:.3g}',(d.users.iloc[-1],d[col].iloc[-1]),
                    textcoords='offset points',xytext=(-4,8),color=INK2,fontsize=9,ha='right')
    fig.suptitle('Figure 7  Scalability with concurrent users (separate panels; no shared y-axis)',
                 y=1.04,fontsize=12,fontweight='bold')
    save(fig,F/'fig7_scalability.png')

# FIGURE 8 -- baseline vs proposed vs oracle
def fig8():
    b=read('table3_baselines.csv')
    if b is None: return
    d=b[b.observable=='reactive'].set_index('method')
    rows=[('RoundRobin','baseline'),('DemandProp+MaxCI','proposed'),('Oracle(upper bound)','upper bound')]
    rows=[(m,l) for m,l in rows if m in d.index]
    cols=[('throughput_mbps','Throughput\n(Mbps)'),('latency_ms','Latency\n(ms)'),
          ('sla_violation_rate','SLA viol.\n(fraction)'),('energy_eff_mbps_per_w','Energy eff.\n(Mbps/W)'),
          ('fairness','Fairness\n(Jain)')]
    fig,axes=plt.subplots(1,len(cols),figsize=(14,3.9))
    for ax,(c,t) in zip(axes,cols):
        v=[d.loc[m,c] for m,_ in rows]
        ax.bar(range(len(v)),v,color=[SERIES[0],SERIES[2],SERIES[1]],width=0.62)
        ax.set_xticks(range(len(v))); ax.set_xticklabels([l for _,l in rows],rotation=20,ha='right')
        ax.set_title(t,fontsize=10)
        for i,x in enumerate(v):
            lab=f'{x:,.0f}' if abs(x)>=1000 else (f'{x:.1f}' if abs(x)>=10 else f'{x:.3f}')
            ax.text(i,x,lab,ha='center',va='bottom',color=INK2,fontsize=9)
        ax.set_ylim(0,max(v)*1.22)
    fig.suptitle('Figure 8  Baseline vs proposed vs per-step oracle (one panel per measure)',
                 y=1.08,fontsize=12,fontweight='bold')
    fig.text(0.5,0.99,'The oracle maximises the composite reward, so a single measure '
             '(e.g. SLA or fairness) can be marginally better under the proposed policy.',
             ha='center',fontsize=9,color=INK2)
    save(fig,F/'fig8_baseline_vs_proposed.png')

# FIGURE 9 -- ablation
def fig9():
    d=read('table4_ablation.csv')
    if d is None: return
    fig,ax=plt.subplots(figsize=(9,0.5*len(d)+1.6))
    barh(ax,list(d.configuration),list(d.reward),fmt='{:.4f}',xlabel='mean reward')
    ax.set_title('Figure 9  Ablation: contribution of each component')
    save(fig,F/'fig9_ablation.png')

# FIGURE 10 -- generalization (extra, load sweep)
def fig10():
    d=read('table5_generalization.csv')
    if d is None: return
    fig,ax=plt.subplots(figsize=(9,4.2))
    x=range(len(d))
    for i,(c,l) in enumerate([('baseline_reward','RoundRobin baseline'),('proposed_reward','proposed'),('oracle_reward','oracle bound')]):
        ax.plot(list(x),d[c],color=SERIES[i],marker='o',ms=6,label=l)
        ax.annotate(l,(len(d)-1,d[c].iloc[-1]),textcoords='offset points',xytext=(6,0),
                    color=SERIES[i],fontsize=9,fontweight='bold',va='center')
    ax.set_xticks(list(x)); ax.set_xticklabels(d.condition,rotation=28,ha='right')
    ax.set_ylabel('mean reward'); ax.legend(loc='lower left')
    ax.set_title('Figure 10  Generalization across network conditions')
    save(fig,F/'fig10_generalization.png')

# FIGURE 11 -- forecaster
def fig11():
    d=read('forecast_metrics.csv')
    if d is None: return
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,metric,t,f in zip(axes,['mae_mbps','r2'],['Forecast MAE (lower is better)','Forecast R2 (higher is better)'],['{:,.0f}','{:.3f}']):
        p=d.pivot(index='split',columns='model',values=metric)
        xs=np.arange(len(p)); w=0.36
        for i,mdl in enumerate(p.columns):
            ax.bar(xs+(i-0.5)*w*1.06,p[mdl],width=w,color=SERIES[i],label=mdl)
            for x,v in zip(xs+(i-0.5)*w*1.06,p[mdl]): ax.text(x,v,f.format(v),ha='center',va='bottom',fontsize=8,color=INK2)
        ax.set_xticks(xs); ax.set_xticklabels(p.index); ax.set_title(t); ax.legend()
        ax.set_ylim(min(0,p.values.min()*1.2),p.values.max()*1.25)
    fig.suptitle('Figure 11  Demand forecaster vs naive persistence (blocked split)',y=1.04,fontsize=12,fontweight='bold')
    save(fig,F/'fig11_forecaster.png')

if __name__=='__main__':
    for f in [fig1,metric_figs,fig7,fig8,fig9,fig10,fig11]:
        try: f()
        except Exception as e: print('  FAILED',f.__name__,type(e).__name__,e)
    print('figures in',F)

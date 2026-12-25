import pandas as pd, numpy as np, glob, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R='/workspace/shaifali/ai6g_work/ai-native-6g-main/results/'; O='/workspace/shaifali/ai6g_work/paper_novel/figures/'
BL,OR,GR,TX='#257de0','#f47230','#8a8a8a','#222222'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#999','axes.spines.top':False,'axes.spines.right':False,'text.color':TX,'axes.labelcolor':TX,'xtick.color':TX,'ytick.color':TX})
m=pd.read_csv(R+'mux_map_summary.csv'); m['kappa']=m.kappa.astype(str)
order=['real','0.3','1','3','10','inf']; lab=['real\ntrace','0.3','1','3','10','∞']
fig,ax=plt.subplots(figsize=(4.6,2.9))
for col,c,name,dy in [('headroom_original_pct',BL,'Original heuristic',4),('headroom_floor_pct',OR,'Floor-repaired heuristic',4)]:
    g=m.groupby('kappa')[col]; mu=[g.mean()[k] for k in order]; lo=[g.min()[k] for k in order]; hi=[g.max()[k] for k in order]
    x=np.arange(6); ax.fill_between(x,lo,hi,color=c,alpha=.15,lw=0); ax.plot(x,mu,'-o',color=c,lw=2,ms=5,mfc=c,mec='white',mew=1.2)
    ax.text(5.08,mu[-1],name,color=TX,va='center',fontsize=8.5)
    ax.plot([],[],color=c,label=name)
ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_xlim(-.3,7.4)
ax.set_xlabel('Mix concentration κ (low = one slice dominates; high = smooth mix)'); ax.set_ylabel('Oracle headroom over policy (%)')
ax.yaxis.grid(True,color='#e6e6e6',lw=.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O+'fig_headroom.png',dpi=300); plt.close(fig)
# fig2
d=pd.concat([pd.read_csv(f) for f in glob.glob(R+'mux_drl_episodes_*.csv')]); d['kappa']=d.kappa.astype(str)
ts=d.groupby(['kappa','algo','train_seed']).reward.mean().reset_index()
A8=pd.read_csv('/workspace/shaifali/ai6g_work/paper_novel/latex/data/all_drl.csv',dtype={'kappa':str}); A8=A8[(A8.phi==0.0)&(A8.obs=='reactive')]
def seeds(k,a):
    return ts[(ts.kappa==k)&(ts.algo==a)].reward.tolist() if k=='real' else A8[(A8.kappa==k)&(A8.algo==a)].reward.tolist()
const={'real':None,'1':0.6466,'inf':0.7059}
import json
rows=[]
for k in ['real','1','inf']:
    r=m[(m.kappa==k)&(m.load==1.0)].iloc[0]
    rows.append(dict(k=k,RR=r.r_round_robin,Orig=r.r_original,Floor=r.r_floor,Oracle=r.r_oracle,
      DQN=seeds(k,'DQN'),PPO=seeds(k,'PPO'),Const=const[k]))
json.dump(rows,open('/tmp/claude-0/s/249878194263/scratchpad/fig2.json','w'))
names=['Round-robin','Original\nheuristic','Floor\nheuristic','DQN','PPO','Oracle']
cols=[GR,BL,OR,'#00b894','#6a4ce2','#222222']
fig,axs=plt.subplots(1,3,figsize=(6.8,2.7),sharey=True)
for ax,r,t in zip(axs,rows,['Real trace (κ→0)','κ = 1','κ = ∞']):
    vals=[r['RR'],r['Orig'],r['Floor'],np.mean(r['DQN']),np.mean(r['PPO']),r['Oracle']]
    ax.bar(range(6),vals,color=cols,width=.7)
    for i,s in [(3,r['DQN']),(4,r['PPO'])]: ax.plot([i]*len(s),s,'o',ms=3.2,color='white',mec='#222',mew=.6)
    ax.set_ylim(.4,.75); ax.set_xticks(range(6)); ax.set_xticklabels(names,rotation=60,ha='right',fontsize=7); ax.set_title(t,fontsize=9)
    pts={3:r['DQN'],4:r['PPO']}
    for i,v in enumerate(vals): ax.text(i,max([v]+list(pts.get(i,[])))+.007,f'{v:.3f}',ha='center',fontsize=6.3)
    ax.yaxis.grid(True,color='#e6e6e6',lw=.6); ax.set_axisbelow(True)
axs[0].set_ylabel('Mean episode reward (load 1.0)')
fig.tight_layout(); fig.savefig(O+'fig_policies.png',dpi=300); plt.close(fig)
print(rows)

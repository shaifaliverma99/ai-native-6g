import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/workspace/shaifali/ai6g_work/paper_novel/latex/'
L=pd.read_csv(D+'data/load_summary.csv',dtype={'kappa':str}); H=pd.read_csv(D+'data/heldout_summary.csv'); H=H[H.split=='heldout']
rows=[]
for _,r in L.iterrows(): rows.append((r.kappa,r.load,r['diff'],r.oracle-r.floor,r.seeds_above))
for cell,k in (('1_0.0','1'),('inf_0.0','inf')):
    h=H[H.cell==cell].iloc[0]; rows.append((k,1.0,h['diff'],h.oracle-h.floor,8))
X=pd.DataFrame(rows,columns=['kappa','load','gain','headroom','seeds']); X['kappa']=X.kappa.map(lambda v:'1' if str(v) in('1','1.0') else 'inf'); X=X.sort_values(['kappa','load'])
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(3.4,2.6))
for k,c,m,lab in (('1','#257de0','o','κ = 1'),('inf','#f47230','s','κ = ∞')):
    x=X[X.kappa==k]; ax.plot(x.load,1e3*x.gain,'-'+m,color=c,lw=1.8,ms=5,label=f'DQN$_t$ − floor, {lab}')
    ax.plot(x.load,1e3*x.headroom,'--',color=c,lw=1.1,alpha=.8,label=f'oracle − floor, {lab}')
ax.axhline(0,color='#888',lw=.8); ax.minorticks_off(); ax.set_xticks([0.5,1,2,3]); ax.set_xticklabels(['0.5','1','2','3'])
ax.set_xlabel('Offered load (× nominal)'); ax.set_ylabel('Reward gain over floor (×10$^{-3}$)'); ax.set_ylim(-1,11); ax.legend(fontsize=6.3,frameon=False,loc='upper right',ncol=1)
ax.yaxis.grid(True,color='#e6e6e6',lw=.6); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(D+'figures/fig_load.png',dpi=300); print(X.round(4).to_string(index=False))

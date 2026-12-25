import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P='/workspace/shaifali/ai6g_work/paper_novel/latex/'; D=P+'data/'; R='/workspace/shaifali/ai6g_work/ai-native-6g-main/results/'
m=pd.read_csv(R+'mux_map_summary.csv'); m['kappa']=m.kappa.astype(str); mm=lambda k,c:m[(m.kappa==k)&(m.load==1.0)].iloc[0][c]
I=pd.read_csv(D+'mux_info_recomputed.csv'); I['kappa']=I.kappa.astype(str); I=I[(I.kappa=='1')&(I.phi==0.9)]; g=lambda mo,c:I[(I['mode']==mo)&(I['class']==c)].reward.iloc[0]
RG=json.load(open(D+'regime_ref_regime95.json')); A=pd.read_csv(D+'all_drl_v2.csv',dtype={'cell':str})
conds=[('Real trace','real_0.0','reactive',mm('real','r_original'),mm('real','r_floor'),'const_real_0.0.npy',mm('real','r_oracle')),
 ('κ = 1','1_0.0','reactive',mm('1','r_original'),mm('1','r_floor'),'const_1_0.0.npy',mm('1','r_oracle')),
 ('κ = ∞','inf_0.0','reactive',mm('inf','r_original'),mm('inf','r_floor'),'const_inf_0.0.npy',mm('inf','r_oracle')),
 ('κ = 1, φ = 0.9','1_0.9','reactive',g('reactive','original'),g('reactive','floor'),'const_1_0.9.npy',I.r_oracle.iloc[0]),
 ('κ = 1, φ = 0.9 (blind)','1_0.9','blind',g('blind','original'),g('blind','floor_prev'),'const_1_0.9.npy',I.r_oracle.iloc[0]),
 ('Regime-switching 95%','regime95','reactive',RG['original'],RG['floor'],'const_regime95.npy',RG['oracle'])]
mean=lambda c,o,a,f:A[(A.cell==c)&(A.obs==o)&(A.algo==a)&(A.cfg==f)].reward.mean() if len(A[(A.cell==c)&(A.obs==o)&(A.algo==a)&(A.cfg==f)])>=3 else np.nan
pol=[('Original heuristic','#257de0','s',True),('Floor heuristic','#f47230','s',False),('Best constant action','#8a8a8a','D',True),
     ('DQN, default','#00b894','o',True),('DQN, tuned','#00b894','o',False),('PPO, default','#6a4ce2','^',True),('PPO, tuned','#6a4ce2','^',False)]
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.0,3.6))
for yi,(lab,c,o,orig,fl,cf,orc) in enumerate(conds[::-1]):
    vals=[orig,fl,np.load(D+cf).max(),mean(c,o,'DQN','default'),mean(c,o,'DQN','tuned'),mean(c,o,'PPO','default'),mean(c,o,'PPO','tuned')]
    for (nm,col,mk,hollow),v in zip(pol,vals):
        ax.plot(100*v/orc,yi,mk,ms=6.5,color=col,mfc='white' if hollow else col,mec=col,mew=1.4,label=nm if yi==0 else None,ls='none')
ax.axvline(100,color='#222',lw=1,ls=':'); ax.text(100.1,5.55,'oracle',fontsize=7.5,va='bottom')
ax.set_yticks(range(6)); ax.set_yticklabels([c[0] for c in conds[::-1]]); ax.set_xlim(75.5,100.8); ax.set_xlabel('Mean reward as % of the 112-action oracle (load 1.0)')
ax.xaxis.grid(True,color='#e6e6e6',lw=.6); ax.set_axisbelow(True)
ax.legend(ncol=4,fontsize=7.2,loc='upper center',bbox_to_anchor=(0.5,1.2),frameon=False,columnspacing=1.0,handletextpad=0.3)
fig.tight_layout(); fig.savefig(P+'figures/fig_main.png',dpi=300); print('ok')

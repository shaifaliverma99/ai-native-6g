import pandas as pd, numpy as np, glob, json
R='/workspace/shaifali/ai6g_work/ai-native-6g-main/results/'; OUT='/workspace/shaifali/ai6g_work/paper_novel/'
m=pd.read_csv(R+'mux_map_summary.csv'); m['kappa']=m.kappa.astype(str)
au=pd.read_csv(R+'mux_audit.csv'); au['kappa']=au.kappa.astype(str)
v=pd.read_csv(R+'mux_verify.csv'); v['kappa']=v.kappa.astype(str)
d=pd.concat([pd.read_csv(f) for f in glob.glob(R+'mux_drl_episodes_*.csv')]); d['kappa']=d.kappa.astype(str)
ts=d.groupby(['kappa','algo','train_seed']).reward.mean().reset_index()
fm=pd.read_csv(R+'forecast_metrics.csv'); cv=pd.read_csv(R+'cont_verify_summary.csv').iloc[0]
order=['real','0.3','1','3','10','inf']; nm={'real':'real trace','0.3':'0.3','1':'1','3':'3','10':'10','inf':'∞'}
def t(rows,head,cls=''):
    h=''.join(f'<th>{x}</th>' for x in head)
    b=''.join('<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)
    return f'<table width="100%" border="1" cellspacing="0" cellpadding="2" style="border-collapse:collapse;font-size:8pt;margin:6pt auto"><tr>{h}</tr>{b}</table>'
# Table 1 audit
T1=t([[nm[k],f"{au[au.kappa==k].single_slice_frac.iloc[0]*100:.1f}",f"{au[au.kappa==k].entropy_norm.iloc[0]:.2f}",f"{au[au.kappa==k].active_slices.iloc[0]:.2f}",int(au[au.kappa==k].epochs.iloc[0])] for k in order],
  ['κ','Single-slice epochs (%)','Norm. mix entropy','Mean active slices','Epochs'])
# Table 2 headroom by kappa (mean [min,max] across 5 loads)
rows=[]
for k in order:
    g=m[m.kappa==k]
    rows.append([nm[k],f"{g.headroom_original_pct.mean():.1f} [{g.headroom_original_pct.min():.1f}, {g.headroom_original_pct.max():.1f}]",
                 f"{g.headroom_floor_pct.mean():.2f} [{g.headroom_floor_pct.min():.2f}, {g.headroom_floor_pct.max():.2f}]"])
T2=t(rows,['κ','Original heuristic headroom % (mean [min, max])','Floor heuristic headroom % (mean [min, max])'])
# Table 3 DRL
const={'real':'n/a','1':'0.6466','inf':'0.7059'}
rows=[]
for k in ['real','1','inf']:
    r=m[(m.kappa==k)&(m.load==1.0)].iloc[0]
    def f(a):
        x=ts[(ts.kappa==k)&(ts.algo==a)].reward; return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"
    rows.append([nm[k],f"{r.r_round_robin:.4f}",f"{r.r_original:.4f}",f"{r.r_floor:.4f}",f(' DQN'.strip()),f('PPO'),const[k],f"{r.r_oracle:.4f}"])
T3=t(rows,['Cond.','RR','Orig. heur.','Floor heur.','DQN','PPO','Best const.','Oracle'])
# Table 4 verify
rows=[]
for (k,l),g in v.groupby(['kappa','load'],sort=False):
    a=g[g.attacked]
    rows.append([nm[k],l,len(g),f"{g.gain_pct.mean():.2f}",f"{g.gain_pct.max():.2f}",len(a),f"{a.gain_attack_pct.mean():.2f}",f"{a.gain_attack_pct.max():.2f}"])
T4=t(rows,['κ','Load','Slots','Candidate-set gain, mean %','max %','Attacked slots','Adversarial gain, mean %','max %'])
# Table 5 forecaster
rows=[[r.split,r.model,f"{r.mae_mbps:.0f}",f"{r.rmse_mbps:.0f}",f"{r.r2:.3f}"] for r in fm.itertuples()]
T5=t(rows,['Split','Model','MAE (Mbps)','RMSE (Mbps)','R²'])
def mm(k,c): return m[(m.kappa==k)&(m.load==1.0)].iloc[0][c]
dq=lambda k:ts[(ts.kappa==k)&(ts.algo=='DQN')].reward
html=open('/workspace/shaifali/ai6g_work/paper_novel/src_scripts/paper_template.html').read()
for key,val in dict(T1=T1,T2=T2,T3=T3,T4=T4,T5=T5).items(): html=html.replace('{{'+key+'}}',val)
open(OUT+'paper.html','w').write(html)
print('ok')

"""Generate booktabs LaTeX tables from results/*.csv (no hand-typed numbers)."""
import pandas as pd, glob, pathlib
R='/workspace/shaifali/ai6g_work/ai-native-6g-main/results/'; O=pathlib.Path(__file__).parent/'tables'
m=pd.read_csv(R+'mux_map_summary.csv'); m['kappa']=m.kappa.astype(str)
au=pd.read_csv(R+'mux_audit.csv'); au['kappa']=au.kappa.astype(str)
v=pd.read_csv(R+'mux_verify.csv'); v['kappa']=v.kappa.astype(str)
d=pd.concat([pd.read_csv(f) for f in glob.glob(R+'mux_drl_episodes_*.csv')]); d['kappa']=d.kappa.astype(str)
ts=d.groupby(['kappa','algo','train_seed']).reward.mean().reset_index()
fm=pd.read_csv(R+'forecast_metrics.csv')
order=['real','0.3','1','3','10','inf']; nm={'real':'real','0.3':'0.3','1':'1','3':'3','10':'10','inf':r'$\infty$'}
def tab(name,spec,head,rows):
    s='\\begin{tabular}{'+spec+'}\n\\toprule\n'+' & '.join(head)+' \\\\\n\\midrule\n'+''.join(' & '.join(map(str,r))+' \\\\\n' for r in rows)+'\\bottomrule\n\\end{tabular}\n'
    (O/f'{name}.tex').write_text(s)
tab('audit','lcccr',['$\\kappa$','Single-slice (\\%)','Norm.\\ entropy','Active slices','Epochs'],
    [[nm[k],f"{au[au.kappa==k].single_slice_frac.iloc[0]*100:.1f}",f"{au[au.kappa==k].entropy_norm.iloc[0]:.2f}",f"{au[au.kappa==k].active_slices.iloc[0]:.2f}",int(au[au.kappa==k].epochs.iloc[0])] for k in order])
rows=[]
for k in order:
    g=m[m.kappa==k]; a,b=g.headroom_original_pct,g.headroom_floor_pct
    rows.append([nm[k],f"{a.mean():.1f} [{a.min():.1f}, {a.max():.1f}]",f"{b.mean():.2f} [{b.min():.2f}, {b.max():.2f}]"])
tab('headroom','lcc',['$\\kappa$','Original (\\%)','Floor (\\%)'],rows)
rows=[]
for (k,l),g in v.groupby(['kappa','load'],sort=False):
    a=g[g.attacked]
    rows.append([nm[k],l,len(g),f"{g.gain_pct.mean():.2f}",f"{g.gain_pct.max():.2f}",f"{a.gain_attack_pct.mean():.2f}",f"{a.gain_attack_pct.max():.2f}"])
tab('verify','lccrrrr',['$\\kappa$','Load','Slots','Cand.\\ mean','Cand.\\ max','Adv.\\ mean','Adv.\\ max'],rows)
import numpy as np, json
D=pathlib.Path(__file__).parent/'data'
A=pd.read_csv(D/'all_drl_v2.csv',dtype={'cell':str})
I=pd.read_csv(D/'mux_info_recomputed.csv'); I['kappa']=I.kappa.astype(str); I=I[(I.kappa=='1')&(I.phi==0.9)]
g=lambda mode,cls:I[(I['mode']==mode)&(I['class']==cls)].reward.iloc[0]
RG=json.load(open(D/'regime_ref_regime95.json'))
mm=lambda k,c:m[(m.kappa==k)&(m.load==1.0)].iloc[0][c]
conds=[ # label, cell, obs, orig, floor, const-file, oracle
 ('real trace ($\\kappa\\!\\to\\!0$)','real_0.0','reactive',mm('real','r_original'),mm('real','r_floor'),'const_real_0.0.npy',mm('real','r_oracle')),
 ('$\\kappa{=}1$','1_0.0','reactive',mm('1','r_original'),mm('1','r_floor'),'const_1_0.0.npy',mm('1','r_oracle')),
 ('$\\kappa{=}\\infty$','inf_0.0','reactive',mm('inf','r_original'),mm('inf','r_floor'),'const_inf_0.0.npy',mm('inf','r_oracle')),
 ('$\\kappa{=}1,\\varphi{=}0.9$','1_0.9','reactive',g('reactive','original'),g('reactive','floor'),'const_1_0.9.npy',I.r_oracle.iloc[0]),
 ('$\\kappa{=}1,\\varphi{=}0.9$, blind','1_0.9','blind',g('blind','original'),g('blind','floor_prev'),'const_1_0.9.npy',I.r_oracle.iloc[0]),
 ('regime-switching (95\\%)','regime95','reactive',RG['original'],RG['floor'],'const_regime95.npy',RG['oracle'])]
def ms(cell,obs,al,cf):
    x=A[(A.cell==cell)&(A.obs==obs)&(A.algo==al)&(A.cfg==cf)].reward
    return f"{x.mean():.4f}$\\pm${x.std(ddof=1):.4f}", len(x)
rows=[]
for lab,cell,obs,o,f,cf,orc in conds:
    c=np.load(D/cf).max(); r=[lab,f"{o:.4f}",f"{f:.4f}",f"{c:.4f}"]
    for al,cfg in (('DQN','default'),('DQN','tuned'),('PPO','default'),('PPO','tuned')):
        t,n=ms(cell,obs,al,cfg); r.append(t if n>=3 else 'n/a')
    r.append(f"{orc:.4f}"); rows.append(r)
tab('drl','lccccccccc',['Condition','Orig.','Floor','Best const.','DQN def.','DQN tuned','PPO def.','PPO tuned','Oracle'][:1]+['Orig.','Floor','Const.','DQN def.','DQN tuned','PPO def.','PPO tuned','Oracle'][:0]+['Orig.','Floor','Const.','DQN$_\\mathrm{d}$','DQN$_\\mathrm{t}$','PPO$_\\mathrm{d}$','PPO$_\\mathrm{t}$','Oracle'],rows)
# held-out table
H=pd.read_csv(D/'heldout_summary.csv'); H=H[H.split=='heldout']
lab={'real_0.0':'real trace','1_0.0':'$\\kappa{=}1$','inf_0.0':'$\\kappa{=}\\infty$','1_0.9':'$\\kappa{=}1,\\varphi{=}0.9$','regime95':'regime-switching'}
sg=lambda x:(f"{x:+.4f}").replace('+0.','+.').replace('-0.0000','.0000').replace('-0.','$-$.')
rows=[[lab[r.cell],f"{r.floor:.4f}",f"{r.dqn:.4f}",f"{sg(r['diff'])} [{sg(r.ci_lo)}, {sg(r.ci_hi)}]",f"{int(r.seeds_above_floor)}/8",f"{100*r.gap_closed:.0f}\\%"] for _,r in H.iterrows()]
tab('heldout','lccccc',['Condition','Floor','DQN$_\\mathrm{t}$','Paired diff.\\ [95\\% CI]','Seeds$>$fl.','Gap cl.'],rows)
# tuning grid
T=pd.read_csv(D/'tune_grid_raw.csv'); G=T.groupby(['algo','p1','p2']).reward.mean().reset_index()
def grid(al,rowv,colv):
    return [[f"{rv:g}"]+[f"{G[(G.algo==al)&(G.p1==rv)&(G.p2==cv)].reward.iloc[0]:.4f}" for cv in colv] for rv in rowv]
s1='\\begin{tabular}{lccc}\n\\toprule\n$\\mathrm{lr}\\backslash\\gamma$ & 0 & 0.5 & 0.95 \\\\\n\\midrule\n'+''.join(' & '.join(r)+' \\\\\n' for r in grid('DQN',[0.0001,0.0003,0.001],[0.0,0.5,0.95]))+'\\bottomrule\n\\end{tabular}\n'
s2='\\begin{tabular}{lccc}\n\\toprule\n$\\mathrm{lr}\\backslash\\mathrm{ent}$ & 0.001 & 0.01 & 0.05 \\\\\n\\midrule\n'+''.join(' & '.join(r)+' \\\\\n' for r in grid('PPO',[0.0001,0.0003,0.001],[0.001,0.01,0.05]))+'\\bottomrule\n\\end{tabular}\n'
(O/'tune_dqn.tex').write_text(s1); (O/'tune_ppo.tex').write_text(s2)
tab('forecast','llrrr',['Split','Model','MAE (Mbps)','RMSE (Mbps)','$R^2$'],[[r.split,r.model,f"{r.mae_mbps:.0f}",f"{r.rmse_mbps:.0f}",f"{r.r2:.3f}"] for r in fm.itertuples()])
print('tables ok')
# row-disjoint validation table
RS=pd.read_csv(D/'rowsplit_summary.csv')
lab2={'1_0.0':'$\\kappa{=}1$','inf_0.0':'$\\kappa{=}\\infty$','1_0.9':'$\\kappa{=}1,\\varphi{=}0.9$'}
tab('rowsplit','lccccc',['Condition','Floor','DQN$_\\mathrm{t}$','Paired diff.\\ [95\\% CI]','Seeds$>$fl.','Gap cl.'],
    [[lab2[r.cell],f"{r.floor:.4f}",f"{r.dqn:.4f}",f"{sg(r['diff'])} [{sg(r.ci_lo)}, {sg(r.ci_hi)}]",f"{int(r.seeds_above)}/8",f"{100*r.gap_closed:.0f}\\%"] for _,r in RS.iterrows()])
print('rowsplit ok')
# ---- v3 tables: two-way bootstrap CIs, load, mechanism, adaptive rule
B=pd.read_csv(D/'boot_summary.csv'); 
def bs(cell,split): return B[(B.cell==cell)&(B.split==split)].iloc[0]
lab3={'real_0.0':'real trace','1_0.0':'$\\kappa{=}1$','inf_0.0':'$\\kappa{=}\\infty$','1_0.9':'$\\kappa{=}1,\\varphi{=}0.9$','regime95':'regime-switching'}
ci=lambda r:f"{sg(r['diff'])} [{sg(r.lo)}, {sg(r.hi)}]"
rows=[]
for _,r in H.iterrows():
    b=bs(r.cell,'heldout'); row=[lab3[r.cell],f"{r.floor:.4f}",f"{r.dqn:.4f}",ci(b),f"{int(r.seeds_above_floor)}/8",(f"{100*b.gap:.0f}\\%").replace("-","$-$")]
    rs=B[(B.cell==r.cell)&(B.split=='rowsplit')]
    row.append(ci(rs.iloc[0]) if len(rs) else '--'); rows.append(row)
tab('heldout2','lcccccc',['Condition','Floor','DQN$_\\mathrm{t}$','Held-out $\\Delta$ [95\\% CI]','Seeds$>$fl.','Gap cl.','Row-disjoint $\\Delta$ [CI]'],rows)
# load table
L=pd.read_csv(D/'load_summary.csv',dtype={'kappa':str}); L['kappa']=L.kappa.map(lambda v:'1' if v in('1','1.0') else 'inf')
rows=[]
for k in ('1','inf'):
    for ld in (0.5,1.0,2.0,3.0):
        if ld==1.0:
            c='1_0.0' if k=='1' else 'inf_0.0'; h=H[H.cell==c].iloc[0]; b=bs(c,'heldout'); rows.append([nm[k],'1',f"{h.oracle-h.floor:+.4f}",f"{sg(h['diff'])}",f"{int(h.seeds_above_floor)}/8"])
        else:
            r=L[(L.kappa==k)&(L.load==ld)].iloc[0]; rows.append([nm[k],f"{ld:g}",f"{r.oracle-r.floor:+.4f}",sg(r['diff']),f"{int(r.seeds_above)}/8"])
rows=[[a,b,c.replace('+0.','.').replace('-0.','$-$.'),d,e] for a,b,c,d,e in rows]
tab('load','clccc',['$\\kappa$','Load','Oracle$-$floor','DQN$_\\mathrm{t}-$floor','Seeds$>$fl.'],rows)
# mechanism table
import glob as _g
M=[]
for f in _g.glob(str(D/'mech'/'mech_*.csv')):
    cell=pathlib.Path(f).stem.split('_',1)[1].rsplit('_',1)[0]; x=pd.read_csv(f); x['cell']=cell; M.append(x)
M=pd.concat(M); rows=[]
for cell in ('real_0.0','1_0.0','inf_0.0'):
    x=M[M.cell==cell]; s=x.need>1; dd=x.r_dqn-x.r_floor; tot=dd.sum(); diff=x.disc_dqn!=x.disc_floor
    rows.append([lab3[cell],f"{100*s.mean():.0f}\\%",sg(dd[s].mean()),sg(dd[~s].mean()),f"{(x.disc_dqn==x.disc_or).mean():.2f}",f"{(x.disc_floor==x.disc_or).mean():.2f}",f"{100*dd[diff].sum()/tot:.0f}\\%"])
tab('mech','lcccccc',['Condition','Short.','$\\Delta$ short.','$\\Delta$ other','Agr.\\ DQN','Agr.\\ fl.','Disc.\\ share'],rows)
print(M.groupby('cell').size().to_dict())
# adaptive rule table
AS=pd.read_csv(D/'adapt_summary.csv'); AB=pd.read_csv(D/'adapt_boot.csv')
rows=[]
for _,r in AS.iterrows():
    b=AB[AB.cell==r.cell].iloc[0]; c=r.cfg.replace(',theta=','/').replace(',A=',', A').replace(',B=',', B')
    rows.append([lab3[r.cell],f"{r.floor:.4f}",f"{r.adapt:.4f}",f"{r.dqn:.4f}",f"{r.oracle:.4f}",f"{100*r.adapt_gap:.0f}\\%",f"{100*r.dqn_gap:.0f}\\%",f"{sg(b.dqn_minus_adapt)} [{sg(b.lo)}, {sg(b.hi)}]"])
tab('adapt','lccccccc',['Condition','Floor','Adapt.','DQN$_\\mathrm{t}$','Oracle','Gap cl.\\ A','Gap cl.\\ D','DQN$-$Adapt.\\ [CI]'],rows)

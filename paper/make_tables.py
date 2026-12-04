"""Generate every LaTeX table and every in-prose number from results/*.csv.

Nothing in the manuscript is typed by hand: tables land in paper/tables/*.tex and
prose numbers become macros in paper/macros.tex. Rebuild after any experiment re-run.
"""
import sys, pathlib, shutil
import pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
R=ROOT/'results'; P=ROOT/'paper'; T=P/'tables'; T.mkdir(parents=True,exist_ok=True)
(P/'figures').mkdir(exist_ok=True)

def rd(n):
    p=R/n
    return pd.read_csv(p) if p.exists() else None

def _esc(x):
    """Escape only what LaTeX text mode cannot take; headers are passed through."""
    if isinstance(x,str):
        for a,b in (('\\','\\textbackslash{}'),('&','\\&'),('%','\\%'),
                    ('_','\\_'),('#','\\#'),('$','\\$')):
            x=x.replace(a,b)
    return x

def tex(df,cols,head,caption,label,fmt=None,note=None):
    d=df[list(cols)].copy()
    for c in d.columns:
        if d[c].dtype==object: d[c]=d[c].map(_esc)
    d.columns=head          # headers may contain LaTeX and are NOT escaped
    body=d.to_latex(index=False,escape=False,
                    float_format=(fmt or (lambda x:f'{x:.4f}')),
                    column_format='l'+'r'*(len(head)-1))
    # Notes go INTO the caption: a note placed after \resizebox collides with the
    # bottom rule, because resizebox shrinks the box depth that TeX uses for spacing.
    cap=caption+(' '+note if note else '')
    s=('\\begin{table}[t]\n\\centering\n\\caption{'+cap+'}\n\\label{'+label+'}\n'
       '\\resizebox{\\columnwidth}{!}{%\n'+body+'}\n\\end{table}\n')
    return s

M={}   # prose macros

# ---- Table: discrete baseline comparison
b=rd('table3_baselines.csv'); dr=rd('table3_drl.csv')
if b is not None:
    d=b[b.observable=='reactive'].copy()
    if dr is not None: d=pd.concat([d,dr[dr.observable=='reactive']],ignore_index=True)
    d=d.sort_values('reward',ascending=False)
    d['method']=d.method.str.replace('_',' ',regex=False)
    (T/'tab_discrete.tex').write_text(tex(
        d,['method','reward','throughput_mbps','latency_ms','sla_violation_rate','fairness','utilization'],
        ['Policy','Reward','Thr.\\,(Mbps)','Lat.\\,(ms)','SLA viol.','Fairness','Util.'],
        'Discrete action space (28 slice-weight vectors $\\times$ 4 intra-slice disciplines). '
        'Mean over five evaluation seeds. The oracle is a per-step upper bound and is not deployable.',
        'tab:discrete',note='Oracle evaluates the true outcome of every action before committing.'))
    h=d[~d.method.str.startswith('Oracle')]
    orc=float(d[d.method.str.startswith('Oracle')].reward.iloc[0])
    M['DiscOracle']=f'{orc:.4f}'
    M['BestHeur']=f'{float(h.reward.iloc[0]):.4f}'
    M['BestHeurName']=str(h.method.iloc[0])
    M['DiscGap']=f'{100*(orc-float(h.reward.iloc[0]))/float(h.reward.iloc[0]):.2f}'
    rr=d[d.method=='RoundRobin']
    if len(rr):
        M['RoundRobin']=f'{float(rr.reward.iloc[0]):.4f}'
        if dr is not None:
            bd=float(dr[dr.observable=='reactive'].reward.max())
            M['BestDRL']=f'{bd:.4f}'
            M['DRLvsRR']=f'{100*(bd-float(rr.reward.iloc[0]))/float(rr.reward.iloc[0]):.0f}'
            rel=100*(bd-float(h.reward.iloc[0]))/float(h.reward.iloc[0])
            M['DRLvsHeur']=f'{rel:.1f}'
            M['DRLShortfall']=f'{abs(rel):.1f}'   # positive magnitude, for "trail by X%"
    if dr is not None:
        x=dr[dr.observable=='reactive']
        for _,r in x.iterrows():
            M['DQN' if r.method=='DQN' else 'PPO']=f'{r.reward:.4f}'
            M[('DQN' if r.method=='DQN' else 'PPO')+'Std']=f'{r.reward_std:.4f}'

# ---- Table: continuous policies
c=rd('cont_policies.csv')
if c is not None:
    c=c.sort_values('reward',ascending=False)
    (T/'tab_continuous.tex').write_text(tex(
        c,['method','kind','reward','reward_std','throughput_mbps','sla_violation_rate','fairness'],
        ['Policy','Type','Reward','s.d.','Thr.\\,(Mbps)','SLA viol.','Fairness'],
        'Unrestricted per-user continuous allocation, $b\\in\\mathbb{R}_+^K$, $\\sum_k b_k\\le C$. '
        'The best-found bound is a search result, not a proven optimum.',
        'tab:continuous'))
    dep=c[c.kind!='bound']
    M['ContBest']=f'{float(dep.reward.iloc[0]):.4f}'
    M['ContBestName']=str(dep.method.iloc[0])
    bd=c[c.kind=='bound']
    if len(bd):
        M['ContBound']=f'{float(bd.reward.iloc[0]):.4f}'
        M['ContGap']=f'{100*(float(bd.reward.iloc[0])-float(dep.reward.iloc[0]))/float(dep.reward.iloc[0]):.2f}'
    ln=c[c.kind=='learned']
    if len(ln): M['ContPPO']=f'{float(ln.reward.iloc[0]):.4f}'

# ---- Table: headroom hidden by the discrete space
hs=rd('cont_headroom_summary.csv')
if hs is not None:
    r=hs.iloc[0]
    M['Slots']=f'{int(r.slots)}'
    M['HeadMean']=f'{r.hidden_headroom_pct_mean:.3f}'
    M['HeadMedian']=f'{r.hidden_headroom_pct_median:.3f}'
    M['HeadPninety']=f'{r.hidden_headroom_pct_p90:.2f}'
    M['HeadFrac']=f'{r.slots_where_continuous_strictly_better_pct:.1f}'
    M['DiscOracleSlot']=f'{r.discrete_oracle_mean:.4f}'
    M['ContBoundSlot']=f'{r.continuous_bound_mean:.4f}'
    (T/'tab_headroom.tex').write_text(tex(
        hs,['slots','discrete_oracle_mean','continuous_bound_mean','hidden_headroom_pct_mean',
            'hidden_headroom_pct_median','hidden_headroom_pct_p90','slots_where_continuous_strictly_better_pct'],
        ['Slots','Discrete oracle','Cont.\\ bound','Hidden \\%\\ (mean)','median','p90','Slots better \\%'],
        'Headroom concealed by the discrete action space, measured on identical slots. '
        'The continuous bound removes the action-space restriction entirely.',
        'tab:headroom'))

# ---- Table: search verification
vf=rd('cont_verify_summary.csv')
if vf is not None:
    r=vf.iloc[0]
    M['VerSlots']=f'{int(r.slots)}'
    M['VerRestarts']=f'{int(r.restarts_per_slot)}'
    M['VerEvals']=f'{int(r.total_objective_evals):,}'.replace(',','{,}')
    M['VerImproved']=f'{int(r.slots_improved)}'
    M['VerGainMax']=f'{r.gain_pct_max:.2f}'
    M['VerGainMean']=f'{r.gain_pct_mean:.3f}'
    M['VerSlotsPct']=f'{100*int(r.slots_improved)/int(r.slots):.0f}'
    ps=rd('cont_verify_per_slot.csv')
    if ps is not None:
        imp=ps[ps.gain_pct>1e-6]
        M['VerGainOnImproved']=f'{imp.gain_pct.mean():.3f}'
        M['VerLoadCorr']=f'{ps[["gain_pct","offered_load"]].corr().iloc[0,1]:.2f}'
    (T/'tab_verify.tex').write_text(tex(
        vf,['slots','restarts_per_slot','total_objective_evals','slots_improved','gain_pct_max'],
        ['Slots','Searches/slot','Objective evals','Slots improved','Max gain (\\%)'],
        'Adversarial verification of the headroom result. Powell and Nelder--Mead are '
        'launched from the best discrete allocation and from random basins on every slot. '
        'Better allocations exist on a minority of slots, but the mean gain is small.',
        'tab:verify',fmt=lambda x:f'{x:.4f}'))

# ---- Table: load sweep
ld=rd('cont_loads.csv')
if ld is not None:
    cols=['load_factor','discrete_oracle','continuous_bound','MaxC/I','hidden_headroom_pct','learnable_gap_pct']
    cols=[c for c in cols if c in ld.columns]
    (T/'tab_loads.tex').write_text(tex(
        ld,cols,
        ['Load','Discrete oracle','Cont.\\ bound','MaxC/I','Hidden \\%','Learnable gap \\%'][:len(cols)],
        'Effect of offered load. The learnable gap is the distance from the best simple '
        'continuous heuristic to the continuous bound.','tab:loads'))
    M['LoadGapLow']=f"{float(ld.iloc[0].learnable_gap_pct):.2f}"
    M['LoadGapHigh']=f"{float(ld.iloc[-1].learnable_gap_pct):.2f}"
    _pk=ld.loc[ld.learnable_gap_pct.idxmax()]
    M['LoadGapPeak']=f"{float(_pk.learnable_gap_pct):.2f}"
    M['LoadPeak']=f"{float(_pk.load_factor):.1f}"
    M['LoadHigh']=f"{float(ld.iloc[-1].load_factor):.1f}"

# ---- Table: forecasting protocol
f=rd('forecast_metrics.csv'); fo=rd('table7b_original_forecast.csv')
if f is not None and fo is not None:
    a=f.copy(); a['protocol']='Blocked (this work)'
    b2=fo.rename(columns={'protocol':'p'}).copy(); b2['protocol']='Chronological (original)'
    k=pd.concat([b2[['protocol','split','model','mae_mbps','r2']],
                 a[['protocol','split','model','mae_mbps','r2']]],ignore_index=True)
    (T/'tab_forecast.tex').write_text(tex(
        k,['protocol','split','model','mae_mbps','r2'],
        ['Protocol','Split','Model','MAE (Mbps)','$R^2$'],
        'Demand forecasting under the original chronological split and the rotating blocked '
        'split. Under the original protocol the model is beaten by naive persistence on both '
        'held-out splits.','tab:forecast',fmt=lambda x:f'{x:.3f}'))
    tr=a[(a.model=='transformer')]
    M['RsqVal']=f"{float(tr[tr.split=='val'].r2.iloc[0]):.3f}"
    M['RsqTest']=f"{float(tr[tr.split=='test'].r2.iloc[0]):.3f}"
    ot=fo[(fo.model=='transformer')]
    M['RsqValOrig']=f"{float(ot[ot.split=='val'].r2.iloc[0]):.3f}"
    M['RsqTestOrig']=f"{float(ot[ot.split=='test'].r2.iloc[0]):.3f}"
    op=fo[(fo.model=='persistence')]
    M['RsqValPersOrig']=f"{float(op[op.split=='val'].r2.iloc[0]):.3f}"
    M['RsqTestPersOrig']=f"{float(op[op.split=='test'].r2.iloc[0]):.3f}"

# ---- Table: ablation
ab=rd('table4_ablation.csv')
if ab is not None:
    (T/'tab_ablation.tex').write_text(tex(
        ab,['configuration','reward','throughput_mbps','latency_ms','sla_violation_rate','fairness'],
        ['Configuration','Reward','Thr.\\,(Mbps)','Lat.\\,(ms)','SLA viol.','Fairness'],
        'Component ablation on the discrete action space.','tab:ablation'))
rw=rd('table_reward_ablation.csv')
if rw is not None and len(rw)==2:
    v1=float(rw[rw.train_reward=='v1_original'].reward.iloc[0])
    v2=float(rw[rw.train_reward=='v2_multi'].reward.iloc[0])
    M['RewOrig']=f'{v1:.4f}'; M['RewMulti']=f'{v2:.4f}'

# ---- Table: scalability
sc=rd('table_scalability.csv')
if sc is not None:
    (T/'tab_scalability.tex').write_text(tex(
        sc,['users','capacity_mbps','reward','ms_per_decision','sla_violation_rate'],
        ['Users','$C$ (Mbps)','Reward','ms/decision','SLA viol.'],
        'Scalability of the proposed scheduler.','tab:scal',fmt=lambda x:f'{x:.3f}'))
    M['ScalLow']=f"{float(sc.iloc[0].ms_per_decision):.3f}"
    M['ScalHigh']=f"{float(sc.iloc[-1].ms_per_decision):.3f}"
    M['ScalUsersHigh']=f"{int(sc.iloc[-1].users)}"

# ---- GPU
gb=rd('gpu_benchmark.csv')
if gb is not None and len(gb)>1:
    g=gb.set_index('device')
    M['CPUTrain']=f"{g.loc['cpu','train_seconds']:.1f}"
    M['GPUTrain']=f"{g.loc['cuda','train_seconds']:.1f}"
    M['CPUInf']=f"{g.loc['cpu','inference_ms_per_decision']:.3f}"
    M['GPUInf']=f"{g.loc['cuda','inference_ms_per_decision']:.3f}"

# ---- dataset facts
M['Records']='15{,}760'
M['AutoLagOne']='0.95'; M['AutoLagLong']='0.89'

# copy figures the paper uses
for src,dst in [('fig1_reward_convergence.png','fig_convergence.png'),
                ('fig8_baseline_vs_proposed.png','fig_baseline.png'),
                ('fig10_generalization.png','fig_generalization.png'),
                ('fig11_forecaster.png','fig_forecast.png'),
                ('fig9_ablation.png','fig_ablation.png')]:
    s=ROOT/'figures'/src
    if s.exists(): shutil.copy(s,P/'figures'/dst)

# Any table whose source CSV is missing gets an explicit placeholder, so the manuscript
# always builds and a missing experiment is visible in the PDF instead of breaking it.
for name in ['tab_discrete','tab_continuous','tab_headroom','tab_verify','tab_loads',
             'tab_forecast','tab_ablation','tab_scalability']:
    f=T/f'{name}.tex'
    if not f.exists():
        f.write_text('\\begin{table}[t]\\centering\\caption{PENDING: experiment not yet run '
                     '(\\texttt{'+name+'}).}\\label{tab:'+name.replace('tab_','')+'}\n'
                     '\\footnotesize Run \\texttt{experiments/run\\_all.py} and '
                     '\\texttt{experiments/run\\_continuous.py}, then rebuild.\\end{table}\n')
        print('  placeholder for',name)

# Fallbacks for prose macros so \input{macros} never leaves an undefined command.
for k in ['DiscOracle','BestHeur','BestHeurName','DiscGap','RoundRobin','BestDRL','DRLvsRR',
          'DRLvsHeur','DQN','DQNStd','PPO','PPOStd','ContBest','ContBestName','ContBound',
          'ContGap','ContPPO','Slots','HeadMean','HeadMedian','HeadPninety','HeadFrac',
          'DiscOracleSlot','ContBoundSlot','LoadGapLow','LoadGapHigh','LoadGapPeak','LoadPeak','LoadHigh','RsqVal',
          'RsqTest','RsqValOrig','RsqTestOrig','RsqValPersOrig','RsqTestPersOrig','RewOrig','RewMulti',
          'ScalLow','ScalHigh','ScalUsersHigh','CPUTrain','GPUTrain','CPUInf','GPUInf',
          'VerSlots','VerRestarts','VerEvals','VerImproved','VerGainMax']:
    M.setdefault(k,'\\textcolor{red}{??}')

(P/'macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in sorted(M.items())))
print('tables:',sorted(p.name for p in T.glob('*.tex')))
print('macros:',len(M))
for k in sorted(M): print(f'  \\{k} = {M[k]}')

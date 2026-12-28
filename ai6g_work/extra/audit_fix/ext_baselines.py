"""Extra baselines + reward-weight sensitivity (audit fix). Usage: ext_baselines.py <weightset> <cell>
Selection of the best variant per family is on TUNE_SEEDS (100-102); reporting on EVAL_SEEDS (0-4)."""
import sys, pathlib, json
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from lib2 import *            # sets sys.path, chdir, defines M, env_fn
import numpy as np, pandas as pd
import src.sixg.env as E
from src.sixg.policies_mux import full_heuristic_suite, floor_suite, _action_index, DISC, UNITS
from src.sixg import policies as P

WS={'base':None,
    'sla_heavy':dict(W_QOS=2*E.W_QOS),
    'thr_heavy':dict(W_THR=2*E.W_THR),
    'fair_heavy':dict(W_FAIR=2*E.W_FAIR),
    'no_energy_latency':dict(W_EE=0.0,W_LAT=0.0)}
wsname,cell=sys.argv[1],sys.argv[2]
if WS[wsname]:
    for k,v in WS[wsname].items(): setattr(E,k,v)

def hamilton(shares,present):
    s=np.where(present,shares,0.0); s=s/(s.sum()+1e-12)*UNITS; u=np.floor(s).astype(int)
    for g in np.argsort(-(s-u))[:UNITS-u.sum()]: u[g]+=1
    return u
def maxmin(need,present):
    cap=np.where(present,need/(need.sum()+1e-12),0.0); a=np.zeros(3); left=1.0; act=present.copy()
    while act.any() and left>1e-9:
        fair=left/act.sum(); sat=act&(cap-a<=fair)
        if sat.any():
            for g in np.flatnonzero(sat): left-=cap[g]-a[g]; a[g]=cap[g]; act[g]=False
        else: a[act]+=fair; left=0
    if left>1e-9 and present.any(): a[present]+=left/present.sum()
    return a
def mk(kind,mode,disc):
    def pol(o,env):
        d=np.array([o[0],o[4],o[8]]); e=np.maximum(np.array([o[1],o[5],o[9]])*2,1e-6); pr=np.array([o[2],o[6],o[10]])>0
        if not pr.any(): return _action_index(env,np.array([2,2,2]),disc)
        sh=d if mode=='demand' else d/e
        u=hamilton(sh,pr) if kind=='hamilton' else hamilton(maxmin(sh,pr),pr)
        return _action_index(env,u,disc)
    return pol
FAM={}
for kind in ('hamilton','maxmin'):
    FAM[kind]={f'{kind}[{m}]+{n}':mk(kind,m,d) for m in ('demand','need') for d,n in DISC.items()}
FAM['wrr321']={f'WRR3:2:1+{n}':(lambda o,env,d=d:_action_index(env,np.array([3,2,1]),d)) for d,n in DISC.items()}
suite=full_heuristic_suite(); orig=['DemandProportional','ChannelAwareGreedy','DemandProp+MaxCI','DemandProp+Coverage','DemandProp+SmallestFirst']
FAM['original']={k:suite[k] for k in orig}; FAM['floor']=floor_suite()
fn=env_fn(cell); rows=[]
def sel(fam):
    t={n:M.episode_table(fn,p,M.TUNE_SEEDS,M.TUNE_EPISODES).reward.mean() for n,p in FAM[fam].items()}
    b=max(t,key=t.get); return b,FAM[fam][b]
orc=M.episode_table(fn,P.oracle_policy,M.EVAL_SEEDS,M.EVAL_EPISODES)
ro=orc.reward.mean(); res={}
for fam in FAM:
    b,p=sel(fam); t=M.episode_table(fn,p,M.EVAL_SEEDS,M.EVAL_EPISODES)
    rows.append(dict(weights=wsname,cell=cell,family=fam,variant=b,reward=t.reward.mean(),sla=t.sla.mean(),oracle=ro,headroom_pct=100*(ro/t.reward.mean()-1)))
pd.DataFrame(rows).to_csv(HERE/f'ext_{wsname}_{cell}.csv',index=False)

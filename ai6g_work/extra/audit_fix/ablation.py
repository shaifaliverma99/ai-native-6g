"""Ablation: which part of the repair matters? 'snap+floor' keeps the ORIGINAL nearest-grid rounding and only adds the
one-unit floor for present slices (taking the unit from the largest slice). Variant chosen on tuning seeds, reported on eval seeds.
Usage: ablation.py <cell>"""
import sys, pathlib
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from lib2 import *
import numpy as np, pandas as pd
from src.sixg.policies_mux import _action_index, DISC, UNITS
from src.sixg import policies as P
cell=sys.argv[1]
def snapfloor(mode,disc):
    def pol(o,env):
        d=np.array([o[0],o[4],o[8]]); e=np.maximum(np.array([o[1],o[5],o[9]])*2,1e-6); pr=np.array([o[2],o[6],o[10]])>0
        if not pr.any(): return _action_index(env,np.array([2,2,2]),disc)
        sh=np.where(pr,d if mode=='demand' else d/e,0.0); sh=sh/(sh.sum()+1e-12)
        a=int(np.argmin(np.abs(env.ACTIONS-sh).sum(1))); u=np.rint(env.ACTIONS[a]*UNITS).astype(int)
        for g in np.flatnonzero(pr & (u==0)):
            u[int(np.argmax(u))]-=1; u[g]+=1
        return _action_index(env,u,disc)
    return pol
cands={f'SnapFloor[{m}]+{n}':snapfloor(m,d) for m in ('demand','need') for d,n in DISC.items()}
fn=env_fn(cell)
t={n:M.episode_table(fn,p,M.TUNE_SEEDS,M.TUNE_EPISODES).reward.mean() for n,p in cands.items()}
b=max(t,key=t.get); e=M.episode_table(fn,cands[b],M.EVAL_SEEDS,M.EVAL_EPISODES)
orc=M.episode_table(fn,P.oracle_policy,M.EVAL_SEEDS,M.EVAL_EPISODES).reward.mean()
pd.DataFrame([dict(cell=cell,variant=b,reward=e.reward.mean(),sla=e.sla.mean(),oracle=orc,headroom_pct=100*(orc/e.reward.mean()-1))]).to_csv(HERE/f'abl_{cell}.csv',index=False)

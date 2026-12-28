import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, itertools
sys.path.insert(0,_W+'/extra')
from lib2 import *
import pandas as pd
from src.sixg.policies_mux import floor_apportion, UNITS, _action_index
cell=sys.argv[1]; fn=env_fn(cell,'reactive')
def make(mode,theta,A,B):
    def pol(o,env):
        d=np.array([o[0],o[4],o[8]]); e=np.maximum(np.array([o[1],o[5],o[9]])*2,1e-6); present=np.array([o[2],o[6],o[10]])>0
        sh=d if mode=='demand' else d/e
        return _action_index(env,floor_apportion(sh,present),A if o[12]>theta else B)
    return pol
res=[]
for mode in ('demand','need'):
    for theta in (0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95):
        for A in range(4):
            for B in range(4):
                if A==B: continue
                t=M.episode_table(fn,make(mode,theta,A,B),M.TUNE_SEEDS,M.TUNE_EPISODES).reward.mean(); res.append((t,mode,theta,A,B))
res.sort(reverse=True); t,mode,theta,A,B=res[0]; print(cell,'best on tuning seeds',res[0],flush=True)
rows=[]
for split,seeds in (('eval',M.EVAL_SEEDS),('heldout',[200,201,202,203,204])):
    x=M.episode_table(fn,make(mode,theta,A,B),seeds,10); x['split']=split; x['policy']='adapt'; rows.append(x)
r=pd.concat(rows); r['cell']=cell; r['cfg']=f'{mode},theta={theta},A={A},B={B}'; r.to_csv(f'{_W}/extra/out5/adapt_{cell}.csv',index=False)

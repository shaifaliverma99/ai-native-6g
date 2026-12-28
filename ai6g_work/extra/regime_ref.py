import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, json
sys.path.insert(0,_W+'/extra')
from lib2 import *
import pandas as pd
from src.sixg import policies as P
from src.sixg.policies_mux import full_heuristic_suite, floor_suite
CELL=sys.argv[1]; fn=env_fn(CELL); suite={k:v for k,v in full_heuristic_suite().items() if k!='Random'}
tune={n:M.episode_table(fn,p,M.TUNE_SEEDS,M.TUNE_EPISODES).reward.mean() for n,p in suite.items() if n!='RoundRobin'}
bo=max(M.ORIG,key=lambda n:tune[n]); bf=max(list(floor_suite()),key=lambda n:tune[n])
ev=lambda p:M.episode_table(fn,p,M.EVAL_SEEDS,M.EVAL_EPISODES).reward.mean()
n=len(fn().ACTIONS)*4; const=np.array([ev((lambda o,env=None,a=a:a)) for a in range(n)])
res=dict(best_original=bo,best_floor=bf,round_robin=ev(suite['RoundRobin']),original=ev(suite[bo]),floor=ev(suite[bf]),oracle=ev(P.oracle_policy),best_const=float(const.max()),best_const_action=int(const.argmax()))
np.save(_W+'/extra/const_'+CELL+'.npy',const)
json.dump(res,open(_W+'/extra/regime_ref_'+CELL+'.json','w'),indent=1); print(res)

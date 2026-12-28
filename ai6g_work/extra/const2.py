import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, os, pathlib
ROOT=pathlib.Path(_W+'/ai-native-6g-main'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments')); os.chdir(ROOT)
import numpy as np, run_mux as M
from src.sixg.env import rollout
for kn,phi in [('1',0.0),('inf',0.0),('1',0.9)]:
    fn=M.env_fn(M.KAPPAS[kn],1.0,phi,'reactive'); n=len(fn().ACTIONS)*4; res=[]
    for a in range(n):
        r=[]
        for s in M.EVAL_SEEDS:
            rr,_=rollout(fn(),(lambda o,env=None,a=a:a),episodes=M.EVAL_EPISODES,seed=s); r+=[x['reward'] for x in rr]
        res.append(np.mean(r))
    res=np.array(res); np.save(f'const_{kn}_{phi}.npy',res); print(kn,phi,'best const',int(res.argmax()),round(res.max(),4),'top5',np.sort(res)[-5:].round(4),flush=True)

import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, pathlib
sys.path.insert(0,_W+'/extra')
from lib2 import *
import torch, pandas as pd; torch.set_num_threads(1)
from src.sixg.agents import train_dqn
cell,obs,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); fn=env_fn(cell,obs)
ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=1e-4,gamma=0.0)
rows=[]
for split,seeds in (('eval',M.EVAL_SEEDS),('heldout',[200,201,202,203,204])):
    t=M.episode_table(fn,ag.policy(),seeds,10); t['split']=split; rows.append(t)
r=pd.concat(rows); r['cell']=cell; r['seed_train']=seed; r.to_csv(f'{_W}/extra/out3/dqn_{cell}_{obs}_{seed}.csv',index=False)

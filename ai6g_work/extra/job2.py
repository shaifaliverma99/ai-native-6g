import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, json, time, pathlib
sys.path.insert(0,_W+'/extra')
from lib2 import *
import torch; torch.set_num_threads(1)
from src.sixg.agents import train_dqn, train_ppo
mode,cell,obs,algo,seed,p1,p2=sys.argv[1:8]; seed=int(seed); p1=float(p1); p2=float(p2)   # DQN: p1=lr p2=gamma ; PPO: p1=lr p2=ent
fn=env_fn(cell,obs)
if algo=='DQN': ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=p1,gamma=p2)
else: ag,h,dt=train_ppo(fn(),device='cpu',seed=seed,iterations=300,horizon=512,lr=p1,ent=p2)
seeds,eps=(M.TUNE_SEEDS,M.TUNE_EPISODES) if mode=='tune' else (M.EVAL_SEEDS,M.EVAL_EPISODES)
t=M.episode_table(fn,ag.policy(),seeds,eps)
json.dump(dict(mode=mode,cell=cell,obs=obs,algo=algo,seed=seed,p1=p1,p2=p2,reward=float(t.reward.mean()),secs=dt),
          open(f'{_W}/extra/out2/{mode}_{cell}_{obs}_{algo}_{seed}_{p1}_{p2}.json','w'))

"""Default-setting DQN/PPO training with the per-episode history saved (for 16-seed learning curves).
Same configuration as job2.py 'final' default runs (DQN lr 1e-3 gamma 0.95; PPO lr 1e-3 ent 0.01)."""
import sys, json, pathlib
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lib2 import *
import torch, pandas as pd; torch.set_num_threads(1)
from src.sixg.agents import train_dqn, train_ppo
cell,algo,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); obs='reactive'
fn=env_fn(cell,obs)
if algo=='DQN': ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=0.001,gamma=0.95)
else: ag,h,dt=train_ppo(fn(),device='cpu',seed=seed,iterations=300,horizon=512,lr=0.001,ent=0.01)
t=M.episode_table(fn,ag.policy(),M.EVAL_SEEDS,M.EVAL_EPISODES)
d=pd.DataFrame(h); d['cell']=cell; d['algo']=algo; d['seed']=seed; d['eval_reward']=float(t.reward.mean())
d.to_csv(HERE/'curves16'/f'{cell}_{algo}_{seed}.csv',index=False)

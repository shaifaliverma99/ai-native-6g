import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
"""One DRL job: train (algo, seed) in a cell, evaluate on the shared 50 episodes. Writes extra/out/*.json"""
import sys, os, json, time, pathlib
ROOT=pathlib.Path(_W+'/ai-native-6g-main'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments')); os.chdir(ROOT)
import numpy as np
kn,phi,obs,algo,seed=sys.argv[1],float(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5])
import torch; torch.set_num_threads(1)
import run_mux as M
from src.sixg.agents import train_dqn, train_ppo
k=M.KAPPAS[kn]; fn=M.env_fn(k,1.0,phi,obs)
if algo=='DQN': ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02)
else: ag,h,dt=train_ppo(fn(),device='cpu',seed=seed,iterations=300,horizon=512)
t=M.episode_table(fn,ag.policy(),M.EVAL_SEEDS,M.EVAL_EPISODES)
out=pathlib.Path(_W+'/extra/out'); out.mkdir(exist_ok=True)
json.dump(dict(kappa=kn,phi=phi,obs=obs,algo=algo,seed=seed,reward=float(t.reward.mean()),secs=dt),open(out/f'{kn}_{phi}_{obs}_{algo}_{seed}.json','w'))
print(kn,phi,obs,algo,seed,round(float(t.reward.mean()),4))

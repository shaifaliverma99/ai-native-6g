"""Tuned DQN (lr 1e-4, gamma 0) trained on tune-half zip mixes, evaluated on eval-half mixes. Usage: dqn.py <n|bw> <seed>"""
import sys, json; sys.path.insert(0,'.')
from zmixlib import *
import torch; torch.set_num_threads(1)
from src.sixg.agents import train_dqn
kind,seed=sys.argv[1],int(sys.argv[2])
ag,h,dt=train_dqn(zfn(kind,'tune')(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=1e-4,gamma=0.0)
t=M.episode_table(zfn(kind,'eval'),ag.policy(),M.EVAL_SEEDS,M.EVAL_EPISODES)
import pathlib; pathlib.Path('dout').mkdir(exist_ok=True)
json.dump(dict(mix=kind,seed=seed,reward=float(t.reward.mean()),sla=float(t.sla.mean())),open(f'dout/{kind}_{seed}.json','w'))

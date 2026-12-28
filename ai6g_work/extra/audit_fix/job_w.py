"""Tuned DQN (lr 1e-4, gamma 0) trained AND evaluated under a re-weighted reward. Usage: job_w.py <weightset> <cell> <seed>"""
import sys, json, pathlib
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from lib2 import *
import torch; torch.set_num_threads(1)
import src.sixg.env as E
from src.sixg.agents import train_dqn
WS={'sla_heavy':dict(W_QOS=2*E.W_QOS),'thr_heavy':dict(W_THR=2*E.W_THR),'fair_heavy':dict(W_FAIR=2*E.W_FAIR),'no_energy_latency':dict(W_EE=0.0,W_LAT=0.0)}
ws,cell,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
for k,v in WS[ws].items(): setattr(E,k,v)
fn=env_fn(cell,'reactive')
ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=1e-4,gamma=0.0)
t=M.episode_table(fn,ag.policy(),M.EVAL_SEEDS,M.EVAL_EPISODES)
(HERE/'wout').mkdir(exist_ok=True)
json.dump(dict(ws=ws,cell=cell,seed=seed,reward=float(t.reward.mean()),sla=float(t.sla.mean())),open(HERE/'wout'/f'{ws}_{cell}_{seed}.json','w'))

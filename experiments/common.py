import sys, pathlib, pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
from src.data import load_primary
from src.sixg.env import SixGSliceEnv, rollout, METRICS
from src.sixg import policies as P
from src.sixg.agents import train_dqn, train_ppo
from src.sixg import tracking

from src.config import get as cfg
# These imports are re-exported on purpose: run_all.py does `from common import ...`
# so this module is the single place that wires up sys.path and the project root.
__all__=['ROOT','load_primary','SixGSliceEnv','rollout','METRICS','P','train_dqn','train_ppo',
         'tracking','eval_policy','agg','fmt','EVAL_SEEDS','TRAIN_SEEDS','EVAL_EPISODES']

EVAL_SEEDS=[0,1,2,3,4]                                  # evaluation episode seeds
TRAIN_SEEDS=cfg(None,'full_6g.yaml').get('evaluation',{}).get('seeds',[42,43,44])
EVAL_EPISODES=10

def agg(rows):
    d=pd.DataFrame(rows)
    return {'reward':d.reward.mean(),**{k:d[k].mean() for k in METRICS}}

def eval_policy(env_fn,policy,seeds=EVAL_SEEDS,episodes=EVAL_EPISODES):
    """Evaluate across evaluation seeds; returns mean and std over seeds."""
    per=[]
    for s in seeds:
        rows,_=rollout(env_fn(),policy,episodes=episodes,seed=s)
        per.append(agg(rows))
    d=pd.DataFrame(per)
    return d.mean().to_dict(), d.std().to_dict()

def fmt(m,s,keys):
    return {k:m[k] for k in keys}|{f'{k}_std':s[k] for k in keys}

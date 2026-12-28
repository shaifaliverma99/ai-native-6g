import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
"""Mechanism: log per-epoch actions of tuned DQN vs floor vs oracle. args: cell seed"""
import sys
sys.path.insert(0,_W+'/extra')
from lib2 import *
import torch, pandas as pd; torch.set_num_threads(1)
from src.sixg.agents import train_dqn
from src.sixg import policies as P
from src.sixg.policies_mux import full_heuristic_suite, reward_vector
cell,seed=sys.argv[1],int(sys.argv[2]); fn=env_fn(cell,'reactive'); suite=full_heuristic_suite()
fl={'1_0.0':'Floor[need]+SmallestFirst','inf_0.0':'Floor[demand]+MaxCI','real_0.0':'Floor[demand]+SmallestFirst'}[cell]
ag,h,dt=train_dqn(fn(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=1e-4,gamma=0.0); pol=ag.policy()
rows=[]
for s in M.EVAL_SEEDS:
    env=fn(); env.rng=np.random.default_rng(s)
    for ep in range(10):
        o=env.reset()
        while True:
            rv=reward_vector(env); d,l,sg,sl=env._slot(); ef=env._eff(sg); need=float((d/np.maximum(ef,1e-6)).sum()/env.capacity)
            ad=pol(o,env); af=suite[fl](o,env); ao=int(np.argmax(rv))
            wd,dd=env.decode(ad); wf,df_=env.decode(af); wo,do=env.decode(ao)
            rows.append(dict(seed=s,ep=ep,t=env.t,need=need,active=len(set(sl.tolist())),a_dqn=ad,a_floor=af,a_or=ao,r_dqn=rv[ad],r_floor=rv[af],r_or=rv.max(),
                             disc_dqn=dd,disc_floor=df_,disc_or=do,w_dqn=tuple(np.round(wd,3)),w_floor=tuple(np.round(wf,3)),w_or=tuple(np.round(wo,3))))
            o,r,done,info=env.step(ad)
            if done: break
pd.DataFrame(rows).to_csv(f'{_W}/extra/out6/mech_{cell}_{seed}.csv',index=False)

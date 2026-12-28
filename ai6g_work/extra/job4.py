import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys
sys.path.insert(0,_W+'/extra')
from lib2 import *
import torch, pandas as pd; torch.set_num_threads(1)
from src.sixg.agents import train_dqn
from src.sixg.mux import MuxSliceEnv
cell,seed=sys.argv[1],int(sys.argv[2]); kn,phi=cell.split('_'); k=M.KAPPAS[kn]; phi=float(phi)
rng=np.random.default_rng(0); mask=rng.random(len(M.DF))<0.7; DA=M.DF[mask].reset_index(drop=True); DB=M.DF[~mask].reset_index(drop=True)
mk=lambda df:(lambda: MuxSliceEnv(df,kappa=k,phi=phi,load_factor=1.0,disciplines=4,observable='reactive'))
fa,fb=mk(DA),mk(DB)
ag,h,dt=train_dqn(fa(),device='cpu',seed=seed,episodes=800,eps1=0.02,lr=1e-4,gamma=0.0)
t=M.episode_table(fb,ag.policy(),M.EVAL_SEEDS,10); t['who']='dqn_tuned'; t['seed_train']=seed; t['cell']=cell
t.to_csv(f'{_W}/extra/out4/dqn_{cell}_{seed}.csv',index=False)

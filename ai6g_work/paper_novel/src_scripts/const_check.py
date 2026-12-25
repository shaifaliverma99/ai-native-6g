import sys, os, pathlib
sys.path.insert(0,'/workspace/shaifali/ai6g_work/ai-native-6g-main'); os.chdir('/workspace/shaifali/ai6g_work/ai-native-6g-main')
import numpy as np, pandas as pd, torch
sys.argv=['x']
from src.data import load_primary
from src.sixg.mux import MuxSliceEnv
from src.sixg.env import rollout
DF=load_primary()
out=[]
for kn,k in [('1',1.0),('inf',np.inf)]:
    fn=lambda: MuxSliceEnv(DF,kappa=k,phi=0.0,load_factor=1.0,disciplines=4,observable='reactive')
    n=len(fn().ACTIONS)*4
    res=[]
    for a in range(n):
        pol=lambda o,env=None,a=a: a
        r=[]
        for s in [0,1,2,3,4]:
            rr,_=rollout(fn(),pol,episodes=10,seed=s); r+= [x['reward'] for x in rr]
        res.append(np.mean(r))
    res=np.array(res); print(kn,'best const action',int(res.argmax()),round(res.max(),4),'n',n, 'top3',np.sort(res)[-3:].round(4))

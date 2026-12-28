import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys, os, pathlib
ROOT=pathlib.Path(_W+'/ai-native-6g-main'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments')); os.chdir(ROOT)
import numpy as np, pandas as pd
import run_mux as M
from src.sixg.policies_mux import make_floor, reward_vector
for load in (1.0,3.0):
    e=M.env_fn(None,load)(); e.rng=np.random.default_rng(0); e.reset(); rows=[]
    pol=make_floor('demand',3)
    for i in range(700):
        d,l,s,sl=e._slot(); ef=e._eff(s); need=(d/np.maximum(ef,1e-6)).sum()/e.capacity
        rv=reward_vector(e); o=e._obs(); a=pol(o,e)
        rows.append(dict(r_pol=rv[a],r_or=rv.max(),need_over_cap=need,gap=(rv.max()-rv[a])/rv[a]*100,single=len(set(sl.tolist()))==1))
        e.step(a)
        if e.t>=e.T: e.reset()
    df=pd.DataFrame(rows); df['short']=df.need_over_cap>1; print('  ratio-of-means headroom %',round((df.r_or.mean()-df.r_pol.mean())/df.r_pol.mean()*100,2),'| mean reward short',round(df[df.short].r_pol.mean(),3),'not short',round(df[~df.short].r_pol.mean(),3),'| share of total gap from short epochs',round(((df.r_or-df.r_pol)[df.short].sum()/(df.r_or-df.r_pol).sum()),3))
    print('load',load,'frac epochs need>capacity',round(df.short.mean(),3),'| mean gap % short',round(df[df.short].gap.mean(),2),'not short',round(df[~df.short].gap.mean(),2) if (~df.short).any() else 'n/a','| overall',round(df.gap.mean(),2),'| corr(need/cap,gap)',round(df.need_over_cap.corr(df.gap),3))

import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
"""Floor heuristic vs best-found unrestricted bound (same slots/protocol as run_mux verify), per cell."""
import sys, os, pathlib, time
ROOT=pathlib.Path(_W+'/ai-native-6g-main'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments')); os.chdir(ROOT)
import numpy as np, pandas as pd
import run_mux as M
from scipy.optimize import minimize
from src.sixg.continuous import ContinuousAllocEnv
from src.sixg.mux import MuxSliceEnv
from src.sixg.policies_mux import make_floor, DISC
class MuxCont(MuxSliceEnv, ContinuousAllocEnv): pass
cells=[('real',1.0,'demand',3),('1',1.0,'need',3),('inf',1.0,'demand',1),('1',2.0,'need',3)]  # cell's selected floor variant (from map)
rows=[]
for kn,load,mode,disc in cells:
    e=MuxCont(M.DF,kappa=M.KAPPAS[kn],load_factor=load,disciplines=4); e.rng=np.random.default_rng(7); e.reset(); rng=np.random.default_rng(11)
    pol=make_floor(mode,disc)
    for i in range(80):
        d,l,s,sl=e._slot(); ef=e._eff(s); n=len(e.ACTIONS)
        o=e._obs(); a=pol(o,e); b,_=e.allocate(e.ACTIONS[a%n],d,ef,sl,a//n); r_floor=e._reward(e._metrics(b,d,l,s,sl,ef))
        best=-1e18
        for a_ in range(n*4):
            bb,_=e.allocate(e.ACTIONS[a_%n],d,ef,sl,a_//n); best=max(best,e._reward(e._metrics(bb,d,l,s,sl,ef)))
        _,_,r_cont=e.best_found_composite(); found=max(best,r_cont)
        if i<24:
            score=lambda b:e._reward(e._metrics(np.maximum(b,0.0),d,l,s,sl,ef))
            cands=e.candidates(); vals=[score(c) for c in cands]; b0=np.asarray(cands[int(np.argmax(vals))],float)
            def neg(z): w=np.exp(z-z.max()); return -score(e.capacity*w/w.sum())
            z0=np.log(np.maximum(b0,1e-9)/e.capacity+1e-12)
            for meth in ('Powell','Nelder-Mead'):
                r=minimize(neg,z0,method=meth,options={'maxiter':2000,'maxfev':2000}); found=max(found,-r.fun)
            for _ in range(6):
                r=minimize(neg,rng.normal(0,2.0,len(d)),method='Powell',options={'maxiter':1500,'maxfev':1500}); found=max(found,-r.fun)
        rows.append(dict(kappa=kn,load=load,slot=i,attacked=i<24,floor=r_floor,oracle=best,found=found))
        _,_,done,_=e.step(np.ones(len(d)))
        if done: e.reset()
    print(kn,load,'done',flush=True)
    pd.DataFrame(rows).to_csv(_W+'/extra/floor_gap.csv',index=False)

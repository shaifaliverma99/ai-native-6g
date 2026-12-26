import sys, os, pathlib, json
ROOT=pathlib.Path(__file__).resolve().parent.parent/'ai-native-6g-main'; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments')); os.chdir(ROOT)
import numpy as np
import run_mux as M
from src.sixg.mux import MuxSliceEnv

class RegimeMuxEnv(MuxSliceEnv):
    """Non-stationary persistent mix: a Markov chain over 3 slice-dominated regimes.
    regime r has share `dom` on slice r and (1-dom)/2 on the others; each epoch the regime switches
    to a uniformly random OTHER regime with probability p_switch. Users are real trace rows."""
    def __init__(self, df, dom=0.7, p_switch=0.1, **kw):
        super().__init__(df, kappa=1.0, phi=0.0, **kw); self.dom=dom; self.p_switch=p_switch
    def _draw_episode(self):
        T,K=self.T,self.K; idx=np.empty((T,K),dtype=np.int64); r=int(self.rng.integers(3))
        for t in range(T):
            if t>0 and self.rng.random()<self.p_switch: r=int(self.rng.choice([x for x in range(3) if x!=r]))
            pi=np.full(3,(1-self.dom)/2); pi[r]=self.dom
            n=self.rng.multinomial(K,pi)
            rows=[self.rng.choice(self.pool[g],size=int(n[g])) for g in range(3) if n[g]>0]; idx[t]=np.concatenate(rows)
        return idx

def env_fn(cell, obs='reactive'):
    if cell=='regime': return lambda: RegimeMuxEnv(M.DF, load_factor=1.0, disciplines=4, observable=obs)
    if cell=='regime95': return lambda: RegimeMuxEnv(M.DF, dom=0.95, load_factor=1.0, disciplines=4, observable=obs)
    kn,phi=cell.split('_'); return M.env_fn(M.KAPPAS[kn],1.0,float(phi),obs)

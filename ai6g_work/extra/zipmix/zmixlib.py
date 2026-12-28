"""Slice mixes taken from slicing-simulations.zip (7,984 sample configurations): per-sample share of eMBB/URLLC/mMTC,
by flow count ('n') or by offered bandwidth ('bw'). Each epoch draws one sample's shares; users are still trace rows.
Samples are split in halves: even index -> tuning, odd -> evaluation."""
import sys, pathlib
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from lib2 import *
import numpy as np, pandas as pd
Z=pd.read_csv(HERE/'zip_mix.csv')
TYPES=['eMBB','URLLC','mMTC']      # slice ids in trace order checked below
def shares(kind):
    a=Z[[f'{kind}_{t}' for t in TYPES]].to_numpy(float); a=a/a.sum(1,keepdims=True); return a
class ZipMixEnv(MuxSliceEnv):
    def __init__(self, df, mixes, **kw):
        super().__init__(df, kappa=1.0, phi=0.0, **kw); self.mixes=mixes
    def _draw_episode(self):
        T,K=self.T,self.K; idx=np.empty((T,K),dtype=np.int64)
        for t in range(T):
            pi=self.mixes[self.rng.integers(len(self.mixes))]
            n=self.rng.multinomial(K,pi)
            rows=[self.rng.choice(self.pool[g],size=int(n[g])) for g in range(3) if n[g]>0]; idx[t]=np.concatenate(rows)
        return idx
def zfn(kind,half,obs='reactive'):
    a=shares(kind); m=a[0::2] if half=='tune' else a[1::2]
    return lambda: ZipMixEnv(M.DF, m, load_factor=1.0, disciplines=4, observable=obs)

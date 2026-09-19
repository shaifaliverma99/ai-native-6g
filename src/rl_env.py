import numpy as np
class ResourceEnv:
    """Original single-user allocation env, kept for baseline reporting (Table 1).

    NOTE: this env has no shared capacity limit, so allocating ~1.0x demand is optimal
    by construction; see src/sixg/env.py for the contended formulation.

    BUGFIX: reset() used to always restart at row 0 while step() ran to the end of the
    trace. Training with a 100-step cap therefore only ever saw the first 100 of 15,760
    rows, yet evaluation swept the whole trace -- a train/evaluate mismatch. Episode
    starts are now sampled across the trace when `random_start=True` (training), while
    the default stays deterministic from row 0 so evaluation remains comparable.
    """
    def __init__(self,df,random_start=False,horizon=None,seed=42):
        self.a=df[['required','latency','signal']].to_numpy(np.float32)
        self.actions=np.array([.50,.65,.80,.95,1.10,1.25],np.float32)   # allocation fractions of demand
        self.random_start=bool(random_start); self.horizon=horizon
        self.rng=np.random.default_rng(seed); self.start=0; self.i=0
    def reset(self,start=None):
        if start is not None: self.start=int(start)%len(self.a)
        elif self.random_start:
            hi=max(1,len(self.a)-(self.horizon or 1))
            self.start=int(self.rng.integers(0,hi))
        else: self.start=0
        self.i=self.start; return self._obs()
    def _obs(self):
        if self.i>=len(self.a): return np.zeros(3,np.float32)
        r,l,s=self.a[self.i]; return np.array([r/100,l/250,(s+110)/65],np.float32)
    def _done(self):
        return self.i>=len(self.a) or (self.horizon is not None and self.i-self.start>=self.horizon)
    def step(self,act):
        r,l,s=self.a[self.i]; alloc=max(.1,r*self.actions[act]); latency=l+max(0,r-alloc)*.8
        # utility: throughput/resource efficiency minus latency and over-allocation cost
        reward=float(1.2*(min(alloc,r)/max(r,1))-0.006*latency-0.002*max(0,alloc-r))
        self.i+=1; done=self._done()
        return (self._obs() if not done else np.zeros(3,np.float32)),reward,done,{'alloc':alloc,'latency':latency}

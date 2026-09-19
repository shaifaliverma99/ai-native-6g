"""Per-user CONTINUOUS allocation: the action space the discrete study could not reach.

WHY THIS EXISTS
---------------
The discrete study allocates through 28 slice-weight vectors x 4 intra-slice disciplines
= 112 actions, and found the best heuristic within ~0.8% of the per-step oracle over that
space. That result is only as strong as the action space: a coarse space can hide
headroom. This module removes the restriction -- the decision is b in R_+^K with
sum_k b_k <= C, of which the 112-action space is a strict subset -- so the remaining
headroom can be measured instead of assumed.

BOUNDS
  throughput_optimal()   EXACT. Maximising sum_k min(d_k, b_k e_k) under a sum-capacity
                         constraint is a fractional knapsack with value density e_k, so
                         filling users in decreasing e_k up to saturation d_k/e_k is
                         provably optimal.
  best_found_composite() BEST-FOUND, NOT PROVEN OPTIMAL. The composite reward contains an
                         SLA indicator (a step) and Jain fairness (ratio of quadratics),
                         so it is neither concave nor smooth. We take the best of a
                         structured candidate set plus multi-start projected-gradient
                         refinement. It is reported as "best found" everywhere.

Physics and metrics are imported from src/sixg/env.py so numbers stay comparable with
the discrete study.
"""
import numpy as np
from .env import (SixGSliceEnv, jain, ALPHA, P_STATIC, BETA, EPS, METRICS)
from .slices import SLICES

class ContinuousAllocEnv(SixGSliceEnv):
    """Same trace and models as SixGSliceEnv, unrestricted per-user allocation.

    Observation is a per-user feature MATRIX (K x 8) rather than a fixed 15-vector, so a
    permutation-equivariant policy can score each user and one network serves any K.
    """
    FEATURES=8

    def __init__(self,df,**kw):
        kw.setdefault('disciplines',1)
        super().__init__(df,**kw)
        self.obs_dim=self.FEATURES
        self.n_actions=None                  # continuous

    # ---- observation -----------------------------------------------------------
    def _user_features(self,d,l,s,sl,e):
        budget=self.lat_budget[sl]
        oh=np.zeros((len(d),3)); oh[np.arange(len(d)),sl]=1.0
        return np.column_stack([
            np.minimum(d/(self.capacity+EPS),1.0),                    # demand share of C
            e/2.0,                                                    # rel. spectral eff.
            np.minimum(l/budget,2.0)/2.0,                             # latency vs budget
            np.minimum(d/np.maximum(e,EPS)/(self.capacity+EPS),1.0),  # need share of C
            oh[:,0],oh[:,1],oh[:,2],                                  # slice identity
            np.full(len(d),min(d.sum()/self.capacity,4.0)/4.0),       # global load
        ]).astype(np.float32)

    def observe(self):
        d,l,s,sl=self._slot(); return self._user_features(d,l,s,sl,self._eff(s))

    def reset(self,start=None):
        super().reset(start); return self.observe()

    # ---- metrics ---------------------------------------------------------------
    def _metrics(self,b,d,l,s,sl,e):
        served=np.minimum(d,b*e); unmet=np.maximum(d-served,0.0)
        sat=served/(d+EPS); lat=l*(1.0+ALPHA*unmet/(d+EPS))
        viol=(lat>self.lat_budget[sl])|(sat<self.rate_req[sl])
        power=P_STATIC+BETA*b.sum(); unused=max(0.0,self.capacity-b.sum())
        info={'throughput_mbps':float(served.sum()),'demand_mbps':float(d.sum()),
              'satisfaction':float(sat.mean()),'latency_ms':float(lat.mean()),
              'p95_latency_ms':float(np.percentile(lat,95)),
              'energy_w':float(power),'energy_eff_mbps_per_w':float(served.sum()/power),
              'utilization':float(b.sum()/self.capacity),'fairness':jain(sat),
              'sla_violation_rate':float(viol.mean()),'unmet_mbps':float(unmet.sum()),
              'waste':float(unused/self.capacity*float(unmet.sum()>1.0)),'discipline':0}
        for g,n in enumerate(SLICES):
            m=sl==g
            info[f'sla_{n}']=float(viol[m].mean()) if m.any() else 0.0
            info[f'thr_{n}']=float(served[m].sum())
            info[f'sat_{n}']=float(sat[m].mean()) if m.any() else 0.0
        return info

    def project(self,w):
        """Map raw non-negative weights onto the feasible set (sum b = C)."""
        w=np.maximum(np.asarray(w,dtype=float),0.0); t=w.sum()
        return (w/t)*self.capacity if t>EPS else np.full(len(w),self.capacity/max(len(w),1))

    def step(self,action):
        d,l,s,sl=self._slot(); e=self._eff(s)
        b=self.project(action)
        info=self._metrics(b,d,l,s,sl,e); r=self._reward(info)
        um=np.array([max(d[sl==g].sum()-info[f'thr_{SLICES[g]}'],0.0)/(d[sl==g].sum()+EPS)
                     if (sl==g).any() else 0.0 for g in range(3)])
        self._prev=(info['utilization'],info['fairness'],um)
        self.t+=1; done=self.t>=self.T
        nxt=self.observe() if not done else np.zeros((self.K,self.FEATURES),np.float32)
        return nxt,float(r),done,info

    # ---- bounds ----------------------------------------------------------------
    def throughput_optimal(self):
        """EXACT throughput maximiser (fractional knapsack by spectral efficiency)."""
        d,l,s,sl=self._slot(); e=self._eff(s)
        need=d/np.maximum(e,EPS); b=np.zeros_like(d); rem=self.capacity
        for k in np.argsort(-e):
            take=min(need[k],rem); b[k]=take; rem-=take
            if rem<=EPS: break
        return b,self._metrics(b,d,l,s,sl,e)

    def candidates(self,include_discrete=True):
        """Structured candidates for the best-found bound.

        `include_discrete` adds the allocation produced by EVERY one of the 112 discrete
        actions, which makes the continuous bound a true superset of the discrete oracle
        and the measured "hidden headroom" non-negative by construction. Without it the
        candidate set was merely a structured sample, and the search could return a
        slightly WORSE value than the discrete oracle on some slots (observed: -0.012%),
        which would be impossible for a genuine superset.
        """
        d,l,s,sl=self._slot(); e=self._eff(s)
        need=d/np.maximum(e,EPS); C=self.capacity; out=[]
        if include_discrete:
            n=len(self.ACTIONS)
            for a in range(n*4):
                b,_=self.allocate(self.ACTIONS[a%n],d,e,sl,a//n)
                out.append(b)
        out.append(self.project(np.ones_like(d)))       # equal
        out.append(self.project(d))                     # demand-proportional
        out.append(self.project(need))                  # need-proportional
        out.append(self.throughput_optimal()[0])        # exact max-C/I
        for order in (np.argsort(need),np.argsort(e)):  # smallest-need / worst-channel first
            b=np.zeros_like(d); rem=C
            for k in order:
                take=min(need[k],rem); b[k]=take; rem-=take
                if rem<=EPS: break
            out.append(b)
        for base in (d,need,np.ones_like(d)):           # need-capped, leftover redistributed
            w=base/(base.sum()+EPS); b=np.minimum(w*C,need); left=C-b.sum()
            if left>EPS:
                short=np.maximum(need-b,0.0)
                if short.sum()>EPS: b=b+np.minimum(short,left*short/short.sum())
            out.append(b)
        for prio in ([0,1,2],[1,0,2],[1,2,0],[2,1,0],[0,2,1],[2,0,1]):   # slice priority sweeps
            b=np.zeros_like(d); rem=C
            for g in prio:
                m=np.flatnonzero(sl==g)
                if not len(m): continue
                nd=need[m]; tot=nd.sum(); give=min(tot,rem)
                b[m]=nd*(give/(tot+EPS)); rem-=give
                if rem<=EPS: break
            out.append(b)
        return out

    def best_found_composite(self,restarts=4,iters=25,seed=0):
        """BEST-FOUND composite-reward allocation (not proven optimal)."""
        d,l,s,sl=self._slot(); e=self._eff(s)
        rng=np.random.default_rng(seed)
        def score(b): return self._reward(self._metrics(np.maximum(b,0.0),d,l,s,sl,e))
        starts=list(self.candidates())
        for _ in range(restarts): starts.append(self.project(rng.random(len(d))+1e-3))
        scored=sorted(((score(np.asarray(b,float)),i) for i,b in enumerate(starts)),reverse=True)
        bestr,bi=scored[0]; best=np.asarray(starts[bi],float).copy()
        h=self.capacity*1e-3
        for _,i in scored[:2]:                      # refine the two best starts
            b=np.asarray(starts[i],float).copy(); step=0.35
            for _ in range(iters):
                base=score(b); g=np.zeros_like(b)
                for k in range(len(b)):
                    bb=b.copy(); bb[k]+=h
                    g[k]=(score(self.project(bb))-base)/h
                nb=self.project(np.maximum(b+step*self.capacity*g/(np.abs(g).max()+EPS),0.0))
                if score(nb)<=base:
                    step*=0.6
                    if step<1e-3: break
                else: b=nb
            r=score(b)
            if r>bestr: bestr,best=r,b.copy()
        return best,self._metrics(best,d,l,s,sl,e),float(bestr)

def rollout_continuous(env,policy,episodes=10,seed=0):
    """policy(obs_matrix, env) -> non-negative weights of length K."""
    env.rng=np.random.default_rng(seed); rows=[]; trace=[]
    for ep in range(episodes):
        o=env.reset(); acc={k:0.0 for k in METRICS}; R=0.0; n=0
        while True:
            w=policy(o,env); o,r,done,info=env.step(w)
            for k in acc: acc[k]+=info[k]
            R+=r; n+=1
            trace.append({'episode':ep,'step':n,'reward':r,**{k:info[k] for k in METRICS}})
            if done: break
        rows.append({'episode':ep,'reward':R/n,**{k:v/n for k,v in acc.items()}})
    return rows,trace

# ---- reference continuous policies -------------------------------------------
def p_equal(o,env): return np.ones(len(o))
def p_demand(o,env): return o[:,0]+1e-6
def p_need(o,env): return o[:,3]+1e-6
def p_maxci(o,env): return env.throughput_optimal()[0]
def p_bestfound(o,env): return env.best_found_composite()[0]

def p_capped_need(o,env):
    """Need-proportional, capped at need, leftover redistributed to short users --
    the strongest simple continuous heuristic."""
    d,l,s,sl=env._slot(); e=env._eff(s)
    need=d/np.maximum(e,EPS); C=env.capacity
    b=np.minimum(need/(need.sum()+EPS)*C,need); left=C-b.sum()
    if left>EPS:
        short=np.maximum(need-b,0.0)
        if short.sum()>EPS: b=b+np.minimum(short,left*short/short.sum())
    return b

CONT_POLICIES={'Equal':p_equal,'DemandProportional':p_demand,'NeedProportional':p_need,
               'MaxC/I (exact throughput opt)':p_maxci,'CappedNeed':p_capped_need}

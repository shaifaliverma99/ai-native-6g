"""Capacity-constrained multi-user, multi-slice resource-allocation environment.

WHY THIS EXISTS
---------------
The original `src/rl_env.py` steps one trace row at a time and lets the agent pick an
allocation as a fraction of that single user's demand, with NO shared capacity limit.
With no coupling between users there is no resource-management problem: allocating
~1.0x demand is optimal by construction, which is why a DQN beats a static policy
there without demonstrating any scheduling intelligence. That env is kept unchanged
for baseline reporting; this module adds the contended formulation.

SYSTEM MODEL (a model defined in this work, driven by real trace demands)
------------------------------------------------------------------------
At each decision epoch the cell serves K concurrent users taken from consecutive rows
of the Zenodo 5G trace. User k has measured demand d_k (Mbps), measured baseline
latency l_k (ms), measured signal s_k (dBm) and a slice sigma_k from src.sixg.slices.
The scheduler splits a finite cell capacity C (Mbps) across the three slices; within a
slice, capacity is allocated proportional to need and capped at need.

  Decision variables : slice capacity shares w = (w_eMBB, w_URLLC, w_mMTC), sum w = 1
  Constraint         : sum_k b_k <= C,  b_k >= 0, and each slice may consume at most
                       OVERBOOK * w_g * C (slice isolation with bounded elasticity).
                       Unbounded spillover was measured to erase the action entirely:
                       all 28 slice-weight choices returned reward 0.6755, i.e. a
                       degenerate MDP in which no scheduling decision matters.
  Channel model      : spectral efficiency e_k = log2(1+SNR_k) / log2(1+SNR_ref),
                       SNR_k(dB) = clip(s_k - NOISE_FLOOR_DBM, 0, SNR_CLIP_DB).
                       A user with a poor channel needs more capacity for the same
                       delivered rate, which is what makes the allocation non-trivial.
  Served rate        : served_k = min(d_k, b_k * e_k)
  Latency model      : lat_k = l_k * (1 + ALPHA * unmet_k / d_k)
  Power model        : P = P_STATIC + BETA * sum_k b_k   (W)

MEASURED vs DEFINED: d_k, l_k, s_k and sigma_k come from the dataset. C, ALPHA,
P_STATIC, BETA, the SNR mapping and the per-slice SLA targets are modelling choices
defined here and listed in the README configuration table. They are not measurements,
and results computed from them are simulation results, not testbed measurements.
"""
import numpy as np
from .slices import SLICES, SLA

NOISE_FLOOR_DBM=-110.0
SNR_CLIP_DB=30.0
SNR_REF_DB=15.0
ALPHA=2.0          # latency inflation per unit of unmet demand fraction
P_STATIC=200.0     # W, load-independent site power
BETA=0.02          # W per Mbps of allocated capacity
EPS=1e-9

# Reward weights for the improved multi-objective reward (sum of positives 0.85).
W_THR,W_QOS,W_FAIR,W_EE,W_LAT,W_WASTE=0.35,0.25,0.15,0.10,0.10,0.05

def jain(x):
    """Jain fairness index over per-user satisfaction ratios; 1.0 == perfectly fair."""
    x=np.asarray(x,dtype=float)
    if x.size==0: return 1.0
    s=x.sum()
    return float(s*s/(x.size*np.square(x).sum()+EPS)) if s>0 else 0.0

def simplex_grid(n=3,g=6):
    """All weight vectors on an n-simplex with granularity 1/g (28 actions for n=3,g=6)."""
    out=[]
    def rec(pre,rem,left):
        if left==1: out.append(pre+[rem/g]); return
        for i in range(rem+1): rec(pre+[i/g],rem-i,left-1)
    rec([],g,n); return np.array(out,dtype=np.float32)

class SixGSliceEnv:
    ACTIONS=simplex_grid(3,6)

    def __init__(self,df,users=20,steps=64,capacity_ratio=0.6,capacity_mbps=None,
                 load_factor=1.0,channel_aware=True,spillover=True,overbook=1.5,
                 observable='reactive',disciplines=4,reward='v2_multi',seed=42):
        self.d=df['required'].to_numpy(np.float64)
        self.l=df['latency'].to_numpy(np.float64)
        self.s=df['signal'].to_numpy(np.float64)
        from .slices import classify
        m=classify(df); sid={n:i for i,n in enumerate(SLICES)}
        self.sl=np.array([sid[m[a]] for a in df['app'].to_numpy()],dtype=np.int64)
        self.K,self.T=int(users),int(steps)
        self.load=float(load_factor); self.channel_aware=bool(channel_aware)
        self.spillover=bool(spillover); self.overbook=float(overbook); self.reward_mode=reward
        # 'reactive': the agent sees the current slot's demand before allocating.
        # 'blind'   : capacity must be committed BEFORE the slot's traffic is known,
        #             so the agent sees only the previous slot. This is the proactive
        #             formulation in which demand prediction has something to do.
        assert observable in ('reactive','blind'); self.observable=observable
        self.capacity=float(capacity_mbps) if capacity_mbps else float(capacity_ratio*self.K*self.d.mean())
        self.lat_budget=np.array([SLA[n]['latency_ms'] for n in SLICES])
        self.rate_req=np.array([SLA[n]['min_rate_frac'] for n in SLICES])
        self.ee_ref=self.capacity/(P_STATIC+BETA*self.capacity)   # normaliser for energy efficiency
        self.rng=np.random.default_rng(seed)
        assert 1<=int(disciplines)<=4, 'disciplines must be 1..4'
        self.disciplines=int(disciplines); self.n_actions=len(self.ACTIONS)*self.disciplines; self.obs_dim=15
        self.i=0; self.t=0; self._prev=(0.0,1.0,np.zeros(3)); self._lag=None

    # ---- channel -------------------------------------------------------------
    def _eff(self,sig):
        if not self.channel_aware: return np.ones_like(sig)
        snr=np.clip(sig-NOISE_FLOOR_DBM,0,SNR_CLIP_DB)
        return np.log2(1+10**(snr/10))/np.log2(1+10**(SNR_REF_DB/10))

    # ---- episode control -----------------------------------------------------
    def reset(self,start=None):
        """Random episode start (the original DQN always restarted at row 0, so it
        only ever saw a 100-row prefix of a 15760-row trace)."""
        span=self.K*self.T
        hi=max(1,len(self.d)-span)
        self.i=int(self.rng.integers(0,hi)) if start is None else int(start)%hi
        self.t=0; self._prev=(0.0,1.0,np.zeros(3)); self._lag=None
        return self._obs()

    def _slot(self):
        j=self.i+self.t*self.K; k=np.arange(j,j+self.K)%len(self.d)
        return self.d[k]*self.load, self.l[k], self.s[k], self.sl[k]

    def _features(self,d,l,s,sl):
        e=self._eff(s); tot=d.sum()+EPS; util,fair,unmet=self._prev; o=[]
        for g in range(3):
            m=sl==g
            o+=[d[m].sum()/tot, float(e[m].mean())/2 if m.any() else 0.0,
                float(m.mean()), float(unmet[g])]
        o+=[min(tot/self.capacity,4.0)/4.0, util, fair]
        return np.array(o,dtype=np.float32)

    def _obs(self):
        if self.observable=='reactive':
            return self._features(*self._slot())
        # Proactive mode: expose the PREVIOUS slot only. At t=0 nothing is known yet.
        return self._lag if self._lag is not None else np.zeros(self.obs_dim,np.float32)

    # ---- allocation ----------------------------------------------------------
    def allocate(self,w,d,e,sl,disc=0):
        """Split C by slice weights w, then apply intra-slice discipline `disc`.

        Disciplines are the standard radio-scheduling families: 0 proportional-to-need,
        1 max-C/I (best channel first), 2 coverage-first (worst channel first),
        3 smallest-need-first (maximise the number of satisfied users).
        """
        w=np.asarray(w,dtype=float); w=w/(w.sum()+EPS)
        need=d/np.maximum(e,EPS)                 # capacity needed to fully serve
        b=np.zeros_like(d); cap=w*self.capacity
        for g in range(3):
            m=sl==g
            if not m.any(): continue
            idx=np.flatnonzero(m); nd=need[idx]; tot=nd.sum()
            if disc==0:
                b[idx]=nd if tot<=cap[g] else cap[g]*nd/(tot+EPS)
            else:
                if disc==1: order=np.argsort(-e[idx])
                elif disc==2: order=np.argsort(e[idx])
                else: order=np.argsort(nd)
                rem=cap[g]
                for j in order:
                    take=min(nd[j],rem); b[idx[j]]=take; rem-=take
                    if rem<=1e-9: break
        if self.spillover:
            # Unused capacity is re-offered to short slices, but a slice can never
            # exceed OVERBOOK x its own assigned share. Without that ceiling the
            # redistribution converges to the same allocation for every w, which
            # makes the slice weights -- the agent's only decision -- irrelevant.
            ceil=self.overbook*cap
            for _ in range(3):
                left=self.capacity-b.sum()
                if left<=1e-6: break
                room=np.zeros_like(b)
                for g in range(3):
                    m=sl==g
                    if not m.any(): continue
                    head=max(0.0,ceil[g]-b[m].sum())        # slice-level headroom
                    sh=np.maximum(need[m]-b[m],0.0)
                    if sh.sum()<=1e-6 or head<=1e-6: continue
                    room[m]=np.minimum(sh,head*sh/sh.sum())
                if room.sum()<=1e-6: break
                b=b+np.minimum(room,left*room/(room.sum()+EPS))
        return b,need

    def decode(self,action):
        """action -> (slice weights, intra-slice discipline)."""
        a=int(action); n=len(self.ACTIONS)
        return self.ACTIONS[a%n], (a//n) if self.disciplines>1 else 0

    def step(self,action):
        if np.isscalar(action) or np.ndim(action)==0: w,disc=self.decode(action)
        else: w,disc=np.asarray(action,float),0
        d,l,s,sl=self._slot(); e=self._eff(s)
        b,need=self.allocate(w,d,e,sl,disc)
        served=np.minimum(d,b*e); unmet=np.maximum(d-served,0.0)
        sat=served/(d+EPS)
        lat=l*(1.0+ALPHA*unmet/(d+EPS))
        viol=(lat>self.lat_budget[sl])|(sat<self.rate_req[sl])
        power=P_STATIC+BETA*b.sum(); alloc=b.sum()
        unused=max(0.0,self.capacity-alloc); still_short=float(unmet.sum()>1.0)
        info={'throughput_mbps':float(served.sum()),'demand_mbps':float(d.sum()),'discipline':int(disc),
              'satisfaction':float(sat.mean()),'latency_ms':float(lat.mean()),
              'p95_latency_ms':float(np.percentile(lat,95)),
              'energy_w':float(power),'energy_eff_mbps_per_w':float(served.sum()/power),
              'utilization':float(alloc/self.capacity),'fairness':jain(sat),
              'sla_violation_rate':float(viol.mean()),'unmet_mbps':float(unmet.sum()),
              'waste':float(unused/self.capacity*still_short),
              'weights':w.tolist()}
        for g,n in enumerate(SLICES):
            m=sl==g
            info[f'sla_{n}']=float(viol[m].mean()) if m.any() else 0.0
            info[f'thr_{n}']=float(served[m].sum()); info[f'sat_{n}']=float(sat[m].mean()) if m.any() else 0.0
        r=self._reward(info)
        um=np.array([unmet[sl==g].sum()/(d[sl==g].sum()+EPS) if (sl==g).any() else 0.0 for g in range(3)])
        self._prev=(info['utilization'],info['fairness'],um)
        self._lag=self._features(d,l,s,sl)     # becomes next step's observation in blind mode
        self.t+=1; done=self.t>=self.T
        return (self._obs() if not done else np.zeros(self.obs_dim,np.float32)),float(r),done,info

    def _reward(self,i):
        thr=i['throughput_mbps']/(i['demand_mbps']+EPS)
        if self.reward_mode=='v1_original':
            # Structure and coefficients of the original reward, applied to this env.
            # Kept to show that the raw -0.006*latency term dominates once latency is
            # in milliseconds and unnormalised.
            return 1.2*thr-0.006*i['latency_ms']-0.002*i['waste']*self.capacity/1000.0
        qos=1.0-i['sla_violation_rate']
        ee=min(i['energy_eff_mbps_per_w']/(self.ee_ref+EPS),1.0)
        latp=min(i['latency_ms']/float(self.lat_budget.mean()),2.0)/2.0
        return (W_THR*thr+W_QOS*qos+W_FAIR*i['fairness']+W_EE*ee
                -W_LAT*latp-W_WASTE*i['waste'])

    def config(self):
        return {'users':self.K,'steps':self.T,'capacity_mbps':round(self.capacity,1),
                'load_factor':self.load,'channel_aware':self.channel_aware,
                'spillover':self.spillover,'overbook':self.overbook,'observable':self.observable,'disciplines':self.disciplines,'reward':self.reward_mode,
                'alpha_latency':ALPHA,'p_static_w':P_STATIC,'beta_w_per_mbps':BETA,
                'snr_clip_db':SNR_CLIP_DB,'snr_ref_db':SNR_REF_DB,'n_actions':self.n_actions}

METRICS=['throughput_mbps','latency_ms','p95_latency_ms','energy_eff_mbps_per_w',
         'utilization','fairness','sla_violation_rate','satisfaction','energy_w','unmet_mbps','waste']

def rollout(env,policy,episodes=20,seed=0):
    """Deterministic-seeded evaluation. Returns per-episode means and the step trace."""
    env.rng=np.random.default_rng(seed); rows=[]; trace=[]
    for ep in range(episodes):
        o=env.reset(); acc={k:0.0 for k in METRICS}; R=0.0; n=0
        while True:
            a=policy(o,env); o,r,d,info=env.step(a)
            for k in acc: acc[k]+=info[k]
            R+=r; n+=1; trace.append({'episode':ep,'step':n,'reward':r,**{k:info[k] for k in METRICS}})
            if d: break
        rows.append({'episode':ep,'reward':R/n,**{k:v/n for k,v in acc.items()}})
    return rows,trace

"""Thin wrapper over the project's real simulator (src/sixg/env.py).

The dashboard never reimplements network behaviour: it builds a SixGSliceEnv and
steps it, exactly as experiments/run_all.py does.
"""
import numpy as np, pandas as pd
from src.data import load_primary
from src.sixg.env import SixGSliceEnv, rollout
from src.sixg.slices import SLICES, SLA

DEFAULTS=dict(users=20,steps=64,capacity_ratio=0.6,load_factor=1.0,channel_aware=True,
              spillover=True,overbook=1.5,observable='reactive',disciplines=4,reward='v2_multi')

def dataset(): return load_primary()

def make_env(df,**kw):
    cfg={**DEFAULTS,**{k:v for k,v in kw.items() if v is not None}}
    return SixGSliceEnv(df,**cfg)

def evaluate(df,policy,episodes=6,seed=0,**kw):
    """Run the real env and return (mean metrics, per-step trace, env config)."""
    env=make_env(df,**kw)
    rows,trace=rollout(env,policy,episodes=episodes,seed=seed)
    m=pd.DataFrame(rows).mean().to_dict()
    return m, pd.DataFrame(trace), env.config()

def single_decision(df,policy,seed=0,**kw):
    """One allocation decision, returning the per-user allocation for inspection."""
    env=make_env(df,**kw); env.rng=np.random.default_rng(seed)
    o=env.reset(); a=policy(o,env)
    w,disc=env.decode(a)
    d,l,s,sl=env._slot(); e=env._eff(s)
    b,need=env.allocate(w,d,e,sl,disc)
    served=np.minimum(d,b*e)
    _,r,_,info=env.step(a)
    users=pd.DataFrame({'user':np.arange(len(d)),
                        'slice':[SLICES[i] for i in sl],
                        'demand_mbps':d,'signal_dbm':s,
                        'spectral_eff_rel':e,'allocated_mbps':b,'served_mbps':served,
                        'satisfaction':served/np.maximum(d,1e-9),
                        'trace_latency_ms':l})
    return {'weights':w,'discipline':int(disc),'reward':float(r),'info':info,
            'users':users,'config':env.config(),'capacity_mbps':env.capacity,'obs':o}

def slot_state(df,seed=0,**kw):
    """The observable network state for the current slot (no action taken)."""
    env=make_env(df,**kw); env.rng=np.random.default_rng(seed); o=env.reset()
    d,l,s,sl=env._slot(); e=env._eff(s)
    per=pd.DataFrame({'slice':[SLICES[i] for i in sl],'demand_mbps':d,
                      'trace_latency_ms':l,'signal_dbm':s,'spectral_eff_rel':e})
    agg=per.groupby('slice').agg(users=('demand_mbps','size'),demand_mbps=('demand_mbps','sum'),
                                 mean_latency_ms=('trace_latency_ms','mean'),
                                 mean_signal_dbm=('signal_dbm','mean'),
                                 mean_spectral_eff=('spectral_eff_rel','mean')).reindex(SLICES).fillna(0)
    agg['sla_latency_target_ms']=[SLA[s_]['latency_ms'] for s_ in agg.index]
    agg['sla_min_rate_frac']=[SLA[s_]['min_rate_frac'] for s_ in agg.index]
    return {'per_user':per,'per_slice':agg.reset_index(),'capacity_mbps':env.capacity,
            'total_demand_mbps':float(d.sum()),'obs':o,'config':env.config()}

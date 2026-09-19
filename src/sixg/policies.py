"""Non-learning allocation policies and an oracle upper bound.

IMPORTANT SCOPE NOTE. The observation exposes the CURRENT slot's per-slice demand, so
the scheduling task is a constrained one-shot allocation with known demands, not a
demand-prediction task. A learned policy can therefore only beat demand-proportional
allocation by learning the per-slice SLA/channel trade-offs -- not by forecasting.
Forecasting is evaluated separately in the `blind` observation mode, where the current
slot's demand is hidden and only the previous slot is visible.
"""
import numpy as np
from .env import SixGSliceEnv, ALPHA, P_STATIC, BETA, jain

def _snap(env,w):
    """Snap a continuous weight vector to the nearest action on the simplex grid."""
    w=np.asarray(w,float); w=w/(w.sum()+1e-9)
    return int(np.argmin(np.linalg.norm(env.ACTIONS-w,axis=1)))

def random_policy(seed=0):
    rng=np.random.default_rng(seed)
    return lambda o,e: int(rng.integers(0,e.n_actions))

def equal_policy(o,env):
    """Round-robin: identical share to every slice regardless of load."""
    return _snap(env,np.ones(3)/3)

def demand_proportional(o,env,disc=0):
    """Greedy heuristic: share proportional to observed per-slice demand."""
    return _snap(env,np.array([o[0],o[4],o[8]])+1e-6)+disc*len(env.ACTIONS)

def with_discipline(fn,disc):
    """Give a weight-only heuristic a fixed intra-slice discipline, so the hand-designed
    baselines can use the same scheduling families the learned policy can reach."""
    return lambda o,env: (fn(o,env)%len(env.ACTIONS))+disc*len(env.ACTIONS)

def need_proportional(o,env):
    """Channel-aware greedy: share proportional to demand / spectral efficiency."""
    d=np.array([o[0],o[4],o[8]]); e=np.maximum(np.array([o[1],o[5],o[9]])*2,1e-6)
    return _snap(env,d/e+1e-6)

def make_static(action):
    """Fixed slice weights; `action` is chosen by exhaustive grid search on train data."""
    return lambda o,env,a=action: int(a)

def grid_search_static(df,episodes=8,seed=123,**kw):
    """Traditional optimization baseline: exhaustive search over every fixed
    (weights, discipline) action, scored on training episodes only."""
    from .env import rollout
    import pandas as pd
    env=SixGSliceEnv(df,**kw); best=(None,-1e9)
    for a in range(env.n_actions):
        rows,_=rollout(env,make_static(a),episodes=episodes,seed=seed)
        r=float(pd.DataFrame(rows).reward.mean())
        if r>best[1]: best=(a,r)
    return best

def oracle_policy(o,env):
    """Upper bound: exhaustively evaluate every action at the current state and keep
    the best realised reward. Uses privileged information (it evaluates the true
    outcome of each action before committing) so it is NOT a deployable policy -- it
    bounds how much any policy could gain within this action space."""
    d,l,s,sl=env._slot(); e=env._eff(s); best=(0,-1e9)
    for a in range(env.n_actions):
        w,disc=env.decode(a); b,need=env.allocate(w,d,e,sl,disc)
        served=np.minimum(d,b*e); unmet=np.maximum(d-served,0.0); sat=served/(d+1e-9)
        # Use the env's own model constants: hardcoding them here would let the oracle
        # silently diverge from the simulator it is supposed to bound.
        lat=l*(1.0+ALPHA*unmet/(d+1e-9))
        viol=(lat>env.lat_budget[sl])|(sat<env.rate_req[sl])
        power=P_STATIC+BETA*b.sum()
        info={'throughput_mbps':served.sum(),'demand_mbps':d.sum(),'latency_ms':lat.mean(),
              'sla_violation_rate':viol.mean(),'fairness':jain(sat),
              'energy_eff_mbps_per_w':served.sum()/power,
              'waste':max(0.0,env.capacity-b.sum())/env.capacity*float(unmet.sum()>1.0)}
        r=env._reward(info)
        if r>best[1]: best=(a,r)
    return best[0]

DISC_NAMES={0:'PropFair',1:'MaxCI',2:'Coverage',3:'SmallestFirst'}

def heuristic_suite():
    """Every hand-designed baseline, including demand-proportional weights combined
    with each intra-slice discipline."""
    s={'Random':random_policy(0),'RoundRobin':equal_policy,
       'DemandProportional':demand_proportional,'ChannelAwareGreedy':need_proportional}
    for d,n in DISC_NAMES.items():
        if d: s[f'DemandProp+{n}']=with_discipline(demand_proportional,d)
    return s

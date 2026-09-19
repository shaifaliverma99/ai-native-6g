"""Resource-management policies: the project's real ones (src/sixg/policies.py)."""
from src.sixg import policies as P

BASELINE_NAME='RoundRobin (static equal split)'
PROPOSED_NAME='Proposed AI (demand + channel aware)'

def baseline(): return P.equal_policy
def proposed(): return P.with_discipline(P.demand_proportional,1)
def oracle():   return P.oracle_policy

def catalogue():
    """All deployable policies plus the oracle bound, as the dashboard offers them."""
    c={BASELINE_NAME:P.equal_policy,
       'Random':P.random_policy(0),
       'DemandProportional':P.demand_proportional,
       'ChannelAwareGreedy':P.need_proportional}
    for d,n in P.DISC_NAMES.items():
        if d: c[f'DemandProp + {n}']=P.with_discipline(P.demand_proportional,d)
    c[PROPOSED_NAME]=proposed()
    c['Oracle (upper bound, not deployable)']=P.oracle_policy
    return c

def learned(path,obs_dim,n_actions,device='cpu'):
    """Load a trained DQN checkpoint if present; returns None when unavailable."""
    import pathlib, torch
    from src.sixg.agents import DQNAgent
    p=pathlib.Path(path)
    if not p.exists(): return None
    ag=DQNAgent(obs_dim,n_actions,device=device)
    try: ag.q.load_state_dict(torch.load(p,map_location=device))
    except Exception: return None
    return ag.policy()

"""Correctness tests for the 6G simulator, splits and agents.
Run: python -m pytest tests -q
"""
import sys, pathlib, numpy as np, pandas as pd, pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import load_primary
from src.sixg.env import SixGSliceEnv, rollout, jain, simplex_grid
from src.sixg.slices import classify, SLICES
from src.sixg import policies as P

@pytest.fixture(scope='module')
def df(): return load_primary()

# ---- data / slices
def test_dataset_loads_clean(df):
    assert len(df)==15760 and df.isna().sum().sum()==0
    assert df.timestamp.is_monotonic_increasing

def test_every_app_gets_exactly_one_slice(df):
    m=classify(df)
    assert set(m)==set(df.app.unique())
    assert set(m.values())<=set(SLICES)

# ---- environment invariants
def test_capacity_constraint_never_violated(df):
    env=SixGSliceEnv(df,disciplines=4); env.reset()
    for a in range(env.n_actions):
        d,l,s,sl=env._slot(); e=env._eff(s); w,disc=env.decode(a)
        b,_=env.allocate(w,d,e,sl,disc)
        assert b.sum()<=env.capacity+1e-6, f'action {a} over-allocated'
        assert (b>=-1e-9).all()

def test_overbooking_ceiling_respected(df):
    env=SixGSliceEnv(df,disciplines=4,overbook=1.5); env.reset()
    d,l,s,sl=env._slot(); e=env._eff(s)
    w=np.array([0.5,0.3,0.2]); b,_=env.allocate(w,d,e,sl,0)
    for g in range(3):
        m=sl==g
        if m.any():
            assert b[m].sum()<=1.5*w[g]*env.capacity+1e-6

def test_served_never_exceeds_demand(df):
    env=SixGSliceEnv(df,disciplines=4); env.reset()
    for _ in range(20):
        _,_,done,info=env.step(np.random.randint(env.n_actions))
        assert info['throughput_mbps']<=info['demand_mbps']+1e-6
        assert 0.0<=info['satisfaction']<=1.0+1e-9
        assert 0.0<=info['sla_violation_rate']<=1.0
        assert 0.0<=info['utilization']<=1.0+1e-6
        if done: break

def test_action_space_is_a_simplex(df):
    g=simplex_grid(3,6)
    assert np.allclose(g.sum(1),1.0) and (g>=0).all()
    env=SixGSliceEnv(df,disciplines=4)
    assert env.n_actions==len(g)*4
    w,disc=env.decode(env.n_actions-1)
    assert disc==3 and np.isclose(w.sum(),1.0)

def test_blind_mode_hides_current_slot(df):
    """The proactive observation must not contain the current slot's demand."""
    env=SixGSliceEnv(df,disciplines=4,observable='blind')
    o=env.reset()
    assert np.allclose(o,0.0), 'first blind observation must be empty'
    react=SixGSliceEnv(df,disciplines=4,observable='reactive')
    o2=react.reset()
    assert not np.allclose(o2,0.0), 'reactive observation must expose current demand'

def test_actions_actually_change_the_outcome(df):
    """Guards the degenerate-MDP bug: unbounded spillover made all actions identical."""
    env=SixGSliceEnv(df,disciplines=4)
    rewards=[]
    for a in range(env.n_actions):
        rows,_=rollout(env,lambda o,e,a=a: a,episodes=2,seed=3)
        rewards.append(pd.DataFrame(rows).reward.mean())
    assert max(rewards)-min(rewards)>0.05, 'action has no effect: MDP is degenerate'

def test_rollout_is_seed_deterministic(df):
    env=SixGSliceEnv(df,disciplines=4)
    a,_=rollout(env,P.demand_proportional,episodes=3,seed=11)
    b,_=rollout(env,P.demand_proportional,episodes=3,seed=11)
    assert pd.DataFrame(a).equals(pd.DataFrame(b))

def test_episode_starts_vary(df):
    """The original DQN always reset to row 0; starts must now be spread over the trace."""
    env=SixGSliceEnv(df); env.rng=np.random.default_rng(0)
    starts={(env.reset(), env.i)[1] for _ in range(30)}
    assert len(starts)>20

# ---- metrics
def test_jain_bounds():
    assert jain([1,1,1,1])==pytest.approx(1.0)
    assert jain([1,0,0,0])==pytest.approx(0.25)
    assert 0.0<=jain([0.2,0.9,0.5])<=1.0

# ---- policies
def test_policies_return_valid_actions(df):
    env=SixGSliceEnv(df,disciplines=4); o=env.reset()
    suite=P.heuristic_suite(); suite['oracle']=P.oracle_policy
    for n,f in suite.items():
        a=f(o,env)
        assert isinstance(a,(int,np.integer)) and 0<=a<env.n_actions, n

def test_oracle_is_at_least_as_good_as_heuristics(df):
    env=SixGSliceEnv(df,disciplines=4)
    mo=pd.DataFrame(rollout(env,P.oracle_policy,episodes=4,seed=5)[0]).reward.mean()
    for n,f in P.heuristic_suite().items():
        m=pd.DataFrame(rollout(env,f,episodes=4,seed=5)[0]).reward.mean()
        assert mo>=m-1e-6, f'oracle beaten by {n} -> oracle is not an upper bound'

# ---- forecasting split
def test_split_blocks_are_disjoint():
    d={n:pd.read_csv(ROOT/f'data/processed/{n}.csv') for n in ['train','val','test']}
    s={k:set(v.block) for k,v in d.items()}
    assert not s['train']&s['val'] and not s['train']&s['test'] and not s['val']&s['test']

def test_split_distributions_are_comparable():
    """The chronological cut gave val/train target variance 0.12; the blocked split
    must keep the splits comparable or the R2 metric is meaningless."""
    d={n:pd.read_csv(ROOT/f'data/processed/{n}.csv') for n in ['train','val','test']}
    tv=d['train'].required.var()
    for k in ['val','test']:
        assert 0.5<d[k].required.var()/tv<2.0, f'{k} variance ratio out of range'

def test_windows_stay_inside_blocks():
    d=pd.read_csv(ROOT/'data/processed/val.csv')
    assert (d.groupby('block').size()>12).all(), 'a block is too short for a 12-step window'

# ---- agents
def test_agents_learn_something(df):
    from src.sixg.agents import train_dqn
    env=SixGSliceEnv(df,disciplines=4)
    ag,hist,_=train_dqn(env,episodes=60,device='cpu',seed=1)
    h=pd.DataFrame(hist)
    assert h.reward[-10:].mean()>h.reward[:10].mean(), 'DQN did not improve at all'
    o=env.reset(); a=ag.act(o,0.0)
    assert 0<=a<env.n_actions

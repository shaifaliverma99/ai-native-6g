"""Tests for the continuous-allocation study and the generated manuscript."""
import sys, pathlib, re
import numpy as np, pandas as pd, pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import load_primary
from src.sixg.continuous import (ContinuousAllocEnv, rollout_continuous, CONT_POLICIES)

@pytest.fixture(scope='module')
def df(): return load_primary()

@pytest.fixture(scope='module')
def env(df): return ContinuousAllocEnv(df,users=20,steps=8)

def test_observation_is_per_user(env):
    o=env.reset()
    assert o.shape==(env.K,env.FEATURES)

def test_projection_respects_capacity(env):
    env.reset()
    for w in [np.ones(env.K),np.random.rand(env.K),np.zeros(env.K)]:
        b=env.project(w)
        assert b.sum()<=env.capacity+1e-6 and (b>=0).all()

def test_throughput_optimum_is_exact(env):
    """Filling by decreasing spectral efficiency must beat any random allocation
    on THROUGHPUT (it is the fractional-knapsack optimum)."""
    env.reset()
    b_opt,info_opt=env.throughput_optimal()
    d,l,s,sl=env._slot(); e=env._eff(s)
    rng=np.random.default_rng(0)
    for _ in range(40):
        b=env.project(rng.random(env.K))
        assert info_opt['throughput_mbps']>=env._metrics(b,d,l,s,sl,e)['throughput_mbps']-1e-6

def test_candidate_set_contains_the_discrete_actions(env):
    """Without this the continuous bound is not a superset of the discrete oracle and
    the measured headroom can come out negative (observed: -0.012%)."""
    env.reset()
    d,l,s,sl=env._slot(); e=env._eff(s)
    cands=env.candidates()
    n=len(env.ACTIONS)
    assert len(cands)>=n*4
    best_c=max(env._reward(env._metrics(np.maximum(c,0),d,l,s,sl,e)) for c in cands)
    best_d=-1e18
    for a in range(n*4):
        b,_=env.allocate(env.ACTIONS[a%n],d,e,sl,a//n)
        best_d=max(best_d,env._reward(env._metrics(b,d,l,s,sl,e)))
    assert best_c>=best_d-1e-12, 'candidate set does not dominate the discrete oracle'

def test_bound_dominates_discrete_oracle_over_many_slots(env):
    env.rng=np.random.default_rng(0); env.reset()
    n=len(env.ACTIONS)
    for _ in range(12):
        d,l,s,sl=env._slot(); e=env._eff(s)
        best_d=max(env._reward(env._metrics(env.allocate(env.ACTIONS[a%n],d,e,sl,a//n)[0],d,l,s,sl,e))
                   for a in range(n*4))
        _,_,r=env.best_found_composite()
        assert r>=best_d-1e-9
        _,_,done,_=env.step(env.throughput_optimal()[0])
        if done: env.reset()

def test_policies_are_feasible_and_finite(env):
    for name,p in CONT_POLICIES.items():
        rows,_=rollout_continuous(env,p,episodes=1,seed=0)
        m=pd.DataFrame(rows).mean()
        assert np.isfinite(m.reward) and 0<=m.utilization<=1+1e-6, name

def test_served_never_exceeds_demand(env):
    env.reset()
    for _ in range(8):
        _,_,done,info=env.step(np.random.rand(env.K))
        assert info['throughput_mbps']<=info['demand_mbps']+1e-6
        if done: break

def test_continuous_ppo_trains(df):
    from src.sixg.agents_cont import train_cont_ppo
    e=ContinuousAllocEnv(df,users=20,steps=16)
    ag,hist,_=train_cont_ppo(e,iterations=12,horizon=128,device='cpu',seed=1)
    h=pd.DataFrame(hist)
    assert len(h)==12 and np.isfinite(h.reward).all()
    o=e.reset(); w,_,_=ag.act(o)
    assert w.shape==(e.K,) and (w>=0).all()

# ---- results files
def test_headroom_results_present_and_non_negative():
    p=ROOT/'results'/'cont_headroom_summary.csv'
    if not p.exists(): pytest.skip('headroom stage not run')
    d=pd.read_csv(p)
    assert d.hidden_headroom_pct_mean.iloc[0]>=-1e-9, 'headroom negative: not a paired superset'

def test_loads_results_non_negative():
    p=ROOT/'results'/'cont_loads.csv'
    if not p.exists(): pytest.skip('loads stage not run')
    d=pd.read_csv(p)
    assert (d.hidden_headroom_pct>=-1e-6).all()

def test_policy_table_uses_one_protocol():
    p=ROOT/'results'/'cont_policies.csv'
    if not p.exists(): pytest.skip('policies stage not run')
    d=pd.read_csv(p)
    assert d.eval_seeds.nunique()==1 and d.eval_episodes.nunique()==1, \
        'policies were not all evaluated on the same protocol'

# ---- manuscript
def test_paper_macros_have_no_unresolved_placeholders():
    m=ROOT/'paper'/'macros.tex'
    if not m.exists(): pytest.skip('macros not generated')
    assert 'textcolor{red}' not in m.read_text(), 'a prose number is unresolved'

def test_paper_macro_names_are_valid_latex():
    m=ROOT/'paper'/'macros.tex'
    if not m.exists(): pytest.skip('macros not generated')
    bad=[n for n in re.findall(r'\\newcommand\{\\([A-Za-z0-9]+)\}',m.read_text()) if any(c.isdigit() for c in n)]
    assert not bad, f'LaTeX command names cannot contain digits: {bad}'

def test_paper_pdf_builds():
    if not (ROOT/'paper'/'main.tex').exists(): pytest.skip('no manuscript')
    pdf=ROOT/'paper'/'main.pdf'
    assert pdf.exists() and pdf.stat().st_size>50_000, 'run paper/build.sh'

def test_paper_has_no_undefined_references():
    log=ROOT/'paper'/'build.log'
    if not log.exists(): pytest.skip('no build log')
    t=log.read_text(errors='ignore')
    assert 'Citation' not in t or 'undefined' not in t.split('Citation')[1][:200]

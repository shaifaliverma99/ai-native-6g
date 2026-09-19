"""Regression tests for each bug fixed in this project.

Every test here corresponds to a defect that was present and is now fixed; the
docstring states the original wrong behaviour so a regression is self-explaining.
"""
import sys, shutil, pathlib, subprocess
import numpy as np, pandas as pd, torch, pytest

ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import load_primary
from src.rl_env import ResourceEnv
from src.models import TemporalTransformer
from src.config import get as cfg_get
from src.sixg.env import SixGSliceEnv, rollout

@pytest.fixture(scope='module')
def df(): return load_primary()

# ---- BUG 1: DQN trained on a 100-row prefix of a 15,760-row trace
def test_original_env_samples_starts_across_the_trace(df):
    """reset() always returned to row 0, so training only ever saw rows 0..99."""
    e=ResourceEnv(df,random_start=True,horizon=100,seed=7)
    starts={(e.reset(),e.start)[1] for _ in range(50)}
    assert len(starts)>40, 'episode starts are not being sampled'
    assert max(starts)>len(df)//2, 'starts never reach the second half of the trace'

def test_original_env_horizon_is_enforced(df):
    e=ResourceEnv(df,random_start=True,horizon=100,seed=7); e.reset()
    n=0
    while True:
        _,_,d,_=e.step(3); n+=1
        if d: break
    assert n==100

def test_original_env_default_is_still_a_full_deterministic_sweep(df):
    """Evaluation must stay comparable: default env starts at 0 and runs the trace."""
    e=ResourceEnv(df); e.reset(); assert e.start==0
    n=0
    while True:
        _,_,d,_=e.step(3); n+=1
        if d: break
    assert n==len(df)

# ---- BUG 2: "Temporal" transformer had no positional encoding
def test_transformer_is_sensitive_to_temporal_order():
    """Without positional encoding, permuting the context changed the output by ~2e-7:
    the model could not distinguish lag 1 from lag 11."""
    torch.manual_seed(0)
    m=TemporalTransformer(6,d_model=32,nhead=4,layers=2,positional=True).eval()
    x=torch.randn(1,12,6)
    with torch.no_grad():
        base=float(m(x))
        idx=torch.randperm(11,generator=torch.Generator().manual_seed(1))
        perm=float(m(torch.cat([x[:,idx],x[:,11:]],1)))
    assert abs(perm-base)>1e-4, 'context order still has no effect on the prediction'

def test_positional_encoding_can_be_ablated():
    m=TemporalTransformer(6,d_model=32,nhead=4,layers=2,positional=False).eval()
    x=torch.randn(1,12,6)
    with torch.no_grad():
        base=float(m(x))
        idx=torch.randperm(11,generator=torch.Generator().manual_seed(1))
        perm=float(m(torch.cat([x[:,idx],x[:,11:]],1)))
    assert abs(perm-base)<1e-4, 'ablation flag should restore order-invariance'

def test_old_checkpoints_still_load():
    """The positional buffer is non-persistent, so pre-fix checkpoints must still load."""
    ck=ROOT/'models'/'forecaster.pt'
    if not ck.exists(): pytest.skip('no checkpoint')
    d=torch.load(ck,map_location='cpu')
    m=TemporalTransformer(len(d['cols']))
    m.load_state_dict(d['state'],strict=True)

# ---- BUG 3: configs shipped but were never read
def test_config_files_are_loadable_and_wired():
    """No script read configs/*.yaml, so editing them did nothing."""
    f=cfg_get('forecast'); r=cfg_get('rl')
    assert {'epochs','batch_size','window','lr','d_model','nhead','layers','dropout'}<=set(f)
    assert {'episodes','max_steps','gamma','lr','replay_size','batch_size'}<=set(r)
    for s in ['scripts/train_forecaster.py','scripts/train_dqn.py','scripts/run_full_6g_framework.py']:
        assert 'src.config' in (ROOT/s).read_text(), f'{s} does not read the config'
    assert cfg_get('evaluation','full_6g.yaml').get('seeds'), 'full_6g.yaml seeds unused'

# ---- BUG 4: multi-agent orchestrator degraded service while reporting SUCCESS
def test_orchestrator_does_not_degrade_service_at_equal_budget():
    """It used to scale every allocation by mean(demand)/max(demand)*0.9, cutting served
    traffic 36.5% and raising latency 71%, while the demo still printed SUCCESS."""
    sys.path.insert(0,str(ROOT/'src'))
    from ainative6g.components import DigitalTwin6G, MultiAgentOrchestrator
    rng=np.random.default_rng(42); d=rng.uniform(1,10,20); budget=float(d.sum())
    twin=DigitalTwin6G(42)
    base=twin.simulate(d,np.full(20,budget/20))
    ai=twin.simulate(d,MultiAgentOrchestrator().act(d,budget)['allocation'])
    assert ai['served']>=base['served'], 'orchestration reduced served traffic'
    assert ai['unmet']<=base['unmet']+1e-9, 'orchestration increased unmet demand'
    assert ai['latency_ms']<=base['latency_ms']+1e-9, 'orchestration increased latency'

def test_orchestrator_respects_the_budget():
    sys.path.insert(0,str(ROOT/'src'))
    from ainative6g.components import MultiAgentOrchestrator
    rng=np.random.default_rng(1); d=rng.uniform(1,10,15); budget=float(d.sum())*0.5
    a=MultiAgentOrchestrator().act(d,budget)['allocation']
    assert a.sum()<=budget+1e-6

# ---- BUG 5: silent fallback to synthetic data
def test_load_primary_refuses_synthetic_only(tmp_path):
    """load_primary() fell back to files[0], which could be the synthetic extension --
    silently producing 'real dataset' results from synthetic data."""
    raw=ROOT/'data'/'raw'; real=raw/'augmented_dataset_ready.csv'
    if not real.exists(): pytest.skip('real dataset not present')
    hidden=tmp_path/'real.csv'; shutil.move(str(real),str(hidden))
    try:
        r=subprocess.run([sys.executable,'-c',
                          'import sys;sys.path.insert(0,%r);from src.data import load_primary;load_primary()'%str(ROOT)],
                         capture_output=True,text=True)
        assert r.returncode!=0 and 'synthetic' in r.stderr.lower()
    finally:
        shutil.move(str(hidden),str(real))

# ---- BUG 6: cwd-dependent paths
def test_scripts_run_from_any_directory():
    """Every script used cwd-relative paths, so they only worked from the project root."""
    r=subprocess.run([sys.executable,str(ROOT/'scripts'/'audit_dataset.py')],
                     cwd='/tmp',capture_output=True,text=True,timeout=600)
    assert r.returncode==0, r.stderr[-400:]
    assert (ROOT/'results'/'audit.json').exists()

# ---- BUG 7: degenerate MDP (unbounded spillover erased the action)
def test_overbooking_keeps_the_action_meaningful(df):
    """With unbounded spillover every one of the 28 slice-weight actions returned
    reward 0.6755 -- the agent's only decision had no effect at all."""
    env=SixGSliceEnv(df,disciplines=1,overbook=1.5)
    r=[pd.DataFrame(rollout(env,lambda o,e,a=a: a,episodes=2,seed=3)[0]).reward.mean()
       for a in range(env.n_actions)]
    assert max(r)-min(r)>0.05

def test_disciplines_argument_is_validated(df):
    with pytest.raises(AssertionError):
        SixGSliceEnv(df,disciplines=0)

# ---- BUG 12: pandas FutureWarning in the experiment registry
def test_tracking_appends_without_pandas_futurewarning(tmp_path, monkeypatch):
    """tracking.log() used pd.concat on a one-row frame whose optional columns (e.g.
    `seed` for heuristics) are all-NA, which raises a FutureWarning about dtype
    inference and is slated to change behaviour. It now appends with csv.DictWriter."""
    import warnings
    from src.sixg import tracking as tr
    monkeypatch.setattr(tr,'SUMMARY',tmp_path/'summary.csv')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        tr.log('a',{'x':1},{'reward':0.1},stage='t')              # creates the file
        tr.log('b',{'x':2},{'reward':0.2},seed=7,stage='t')        # seed appears late
        tr.log('c',{'x':3},{'reward':0.3,'extra_metric':9},stage='t')  # new column
    d=pd.read_csv(tmp_path/'summary.csv')
    assert len(d)==3, 'rows were lost while appending'
    assert 'extra_metric' in d.columns, 'a newly reported metric must widen the file'
    assert d.algorithm.tolist()==['a','b','c'], 'earlier rows must survive widening'
    assert float(d[d.algorithm=='c'].extra_metric.iloc[0])==9

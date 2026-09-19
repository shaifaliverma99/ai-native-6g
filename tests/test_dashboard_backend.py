"""Unit tests for the dashboard backend: simulation, allocation, orchestration,
metric arithmetic, result saving, model loading and missing-data handling."""
import sys, json, pathlib, shutil
import pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from dashboard.backend import (simulator as S, resource_manager as RM, orchestrator as O,
                               evaluator as E, topology as T, experiments as X, runs as RU,
                               predictor as PR, hardware as HW, capabilities as CAP)

@pytest.fixture(scope='module')
def df(): return S.dataset()

# ---- simulation
def test_simulator_uses_the_project_env(df):
    m,tr,cfg=S.evaluate(df,RM.proposed(),episodes=2,seed=0)
    assert cfg['n_actions']==112 and cfg['users']==20
    assert set(['throughput_mbps','latency_ms','sla_violation_rate','fairness'])<=set(m)
    assert len(tr)>0 and 'reward' in tr

def test_simulation_respects_the_capacity_constraint(df):
    r=S.single_decision(df,RM.proposed(),seed=1)
    assert r['users'].allocated_mbps.sum()<=r['capacity_mbps']+1e-6

def test_served_never_exceeds_demand(df):
    r=S.single_decision(df,RM.proposed(),seed=2)
    assert (r['users'].served_mbps<=r['users'].demand_mbps+1e-6).all()

def test_config_overrides_are_applied(df):
    _,_,cfg=S.evaluate(df,RM.baseline(),episodes=1,seed=0,users=50,load_factor=2.0)
    assert cfg['users']==50 and cfg['load_factor']==2.0

# ---- resource management
def test_policy_catalogue_is_callable(df):
    from src.sixg.env import SixGSliceEnv
    env=SixGSliceEnv(df,disciplines=4)
    o=env.reset()
    for name,pol in RM.catalogue().items():
        a=pol(o,env)
        assert 0<=int(a)<env.n_actions, name

def test_proposed_beats_static_baseline(df):
    mb,_,_=S.evaluate(df,RM.baseline(),episodes=4,seed=0)
    ma,_,_=S.evaluate(df,RM.proposed(),episodes=4,seed=0)
    assert ma['reward']>mb['reward']

def test_oracle_bounds_the_proposed_policy(df):
    ma,_,_=S.evaluate(df,RM.proposed(),episodes=3,seed=0)
    mo,_,_=S.evaluate(df,RM.oracle(),episodes=3,seed=0)
    assert mo['reward']>=ma['reward']-1e-9

def test_missing_learned_checkpoint_returns_none():
    assert RM.learned('models/does_not_exist.pt',15,112) is None

# ---- orchestration
def test_orchestrator_reports_every_slice(df):
    o=O.orchestrate(df,seed=0)
    assert len(o['per_slice'])==3
    assert abs(sum(r['capacity_share'] for r in o['per_slice'])-1.0)<1e-6

def test_slice_matching_respects_sla_targets():
    assert O.match_slice(10.0,0.95)=='URLLC'
    assert O.match_slice(200.0,0.50) in ('URLLC','eMBB','mMTC')
    assert O.match_slice(0.5,0.99) is None    # tighter than any registered slice

def test_impossible_request_is_rejected_with_a_reason(df):
    a=O.admit(df,'impossible',latency_ms=0.5,bandwidth_mbps=10,min_rate_frac=0.99,seed=0)
    assert a['admitted'] is False and 'No slice meets' in a['reason']

# ---- metric arithmetic
def test_improvement_orientation():
    assert E.improvement(100,150,'throughput_mbps')==pytest.approx(50.0)   # higher better
    assert E.improvement(100,50,'latency_ms')==pytest.approx(50.0)         # lower better
    assert E.improvement(0.5,0.25,'sla_violation_rate')==pytest.approx(50.0)
    assert E.improvement(1,1,'utilization') is None                        # no direction

def test_compare_produces_one_row_per_shared_metric(df):
    mb,_,_=S.evaluate(df,RM.baseline(),episodes=1,seed=0)
    ma,_,_=S.evaluate(df,RM.proposed(),episodes=1,seed=0)
    c=E.compare(mb,ma)
    assert len(c)>=10 and 'Improvement %' in c and 'Provenance' in c

# ---- topology
def test_topology_is_built_from_the_real_slot(df):
    t=T.build(df,RM.proposed(),seed=0,max_users=10)
    kinds={n['kind'] for n in t['nodes']}
    assert kinds=={'core','slice','ue'}
    assert len(t['edges'])>0

# ---- provenance / integrity
def test_unmodelled_metrics_are_flagged_not_guessed():
    for m in ['packet_loss','cpu_allocation','edge_capacity','cloud_capacity','routing','vnf_placement']:
        assert CAP.provenance(m)=='UNAVAILABLE'
        assert not CAP.is_available(m)
        assert len(CAP.explain(m))>20

def test_modelled_metrics_declare_provenance():
    for m in ['throughput_mbps','latency_ms','fairness','sla_violation_rate']:
        assert CAP.provenance(m) in ('SIM','REAL','EXPERIMENT')

def test_unknown_metric_is_not_silently_accepted():
    assert CAP.provenance('made_up_metric')=='UNKNOWN'

# ---- result saving / reproducibility
def test_run_saving_writes_config_and_results(tmp_path,df):
    m,tr,cfg=S.evaluate(df,RM.proposed(),episodes=1,seed=7)
    rid,d=RU.save('unit_test',cfg,m,seed=7,extra=tr)
    try:
        c=json.loads((d/'experiment_config.json').read_text())
        r=json.loads((d/'results.json').read_text())
        assert c['seed']==7 and c['kind']=='unit_test' and c['run_id']==rid
        assert 'timestamp' in c and 'environment' in c and 'model_version' in c
        assert 'throughput_mbps' in r
        assert (d/'results.csv').exists() and (d/'per_step.csv').exists()
    finally:
        shutil.rmtree(d,ignore_errors=True)

# ---- experiment access / missing data handling
def test_missing_table_returns_none_instead_of_raising():
    assert X.get('definitely_not_a_table.csv') is None
    assert X.has('definitely_not_a_table.csv') is False

def test_known_tables_are_declared():
    assert 'table3_baselines.csv' in X.TABLES and 'table4_ablation.csv' in X.TABLES

# ---- model loading
def test_forecaster_loads_when_present():
    if not PR.available(): pytest.skip('forecaster not trained')
    b=PR.load('cpu')
    assert b is not None and b['model'] is not None and len(b['cols'])>0
    p=PR.predict_split(b,'val',limit=64)
    assert p is not None and {'actual_mbps','predicted_mbps'}<=set(p.columns)

# ---- hardware detection
def test_hardware_detection_never_hardcodes_a_device():
    assert HW.device() in ('cpu','cuda')
    g=HW.gpu()
    assert isinstance(g['available'],bool)
    if not g['available']: assert g['name']=='n/a'
    h=HW.host()
    assert h['torch'] and h['python']

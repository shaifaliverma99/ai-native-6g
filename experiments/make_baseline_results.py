"""Measure the ORIGINAL project baseline and write BASELINE_RESULTS.json / .csv.

Every number is measured here. Metrics the original project does not implement are
recorded as null/"N/A" with a reason -- never estimated.
"""
import sys, json, time, platform, pathlib, subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
import pandas as pd, torch
try: import psutil
except ImportError: psutil=None
from src.data import load_primary
from src.rl_env import ResourceEnv

NOT_IMPLEMENTED={
 'throughput':'Original env has no capacity constraint and no aggregate throughput metric.',
 'packet_loss':'No packet-level model anywhere in the project.',
 'resource_utilization':'Undefined without a capacity constraint (original env allocates freely).',
 'energy_consumption':'No power model in the original env (added later in src/sixg/env.py).',
 'qos_satisfaction':'No SLA/QoS targets in the original env.',
 'sla_violations':'No SLA targets in the original env.',
 'fairness':'Single user per step: fairness is undefined.',
 'spectral_efficiency':'Capacity expressed in Mbps, never in Hz.',
}

def timed(cmd,label):
    p0=psutil.Process() if psutil else None
    cpu0=p0.cpu_times() if p0 else None
    t0=time.perf_counter()
    r=subprocess.run(cmd,capture_output=True,text=True)
    dt=time.perf_counter()-t0
    cpu=None
    if p0:
        c1=p0.cpu_times(); cpu=round((c1.user-cpu0.user)+(c1.system-cpu0.system),2)
    return {'step':label,'command':' '.join(str(c) for c in cmd),'returncode':r.returncode,
            'wall_seconds':round(dt,2),'child_cpu_seconds':cpu,
            'stdout_tail':(r.stdout or '').strip().splitlines()[-4:],
            'stderr_tail':(r.stderr or '').strip().splitlines()[-4:]}

def main():
    print('measuring the original pipeline...')
    steps=[]
    steps.append(timed([sys.executable,'scripts/audit_dataset.py'],'audit_dataset'))
    steps.append(timed([sys.executable,'scripts/prepare_data.py'],'prepare_data'))
    steps.append(timed([sys.executable,'scripts/train_forecaster.py','--epochs','15','--batch-size','256'],'train_forecaster'))
    steps.append(timed([sys.executable,'scripts/train_dqn.py'],'train_dqn'))
    steps.append(timed([sys.executable,'scripts/evaluate.py'],'evaluate'))
    for s in steps: print(f"  {s['step']:18s} rc={s['returncode']} {s['wall_seconds']:7.2f}s")

    base=pd.read_csv('results/baseline_comparison.csv')       # original env, Table 1
    fc=pd.read_csv('results/forecast_metrics.csv')            # forecaster, fixed protocol
    fc_orig=(pd.read_csv('results/table7b_original_forecast.csv')
             if pathlib.Path('results/table7b_original_forecast.csv').exists() else None)

    df=load_primary()
    env=ResourceEnv(df)
    g={'available':torch.cuda.is_available()}
    if g['available']:
        p=torch.cuda.get_device_properties(0)
        g.update(name=torch.cuda.get_device_name(0),total_gib=round(p.total_memory/2**30,2),
                 cuda=torch.version.cuda,capability=f'{p.major}.{p.minor}',
                 peak_alloc_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
    out={
     'meta':{'generated':time.strftime('%Y-%m-%dT%H:%M:%S'),
             'phase':'Phase 2 - original project baseline',
             'note':'Measured on the ORIGINAL pipeline (src/rl_env.py). Simulation results, '
                    'not real-world measurements.',
             'python':platform.python_version(),'torch':torch.__version__,
             'platform':platform.platform(),
             'cpu_count':(psutil.cpu_count() if psutil else None),
             'ram_total_gib':(round(psutil.virtual_memory().total/2**30,1) if psutil else None),
             'gpu':g},
     'dataset':{'source':'Zenodo DOI 10.5281/zenodo.21625252','file':'augmented_dataset_ready.csv',
                'records':int(len(df)),'missing_values':int(df.isna().sum().sum()),
                'span':[str(df.timestamp.min()),str(df.timestamp.max())],
                'provenance':'REAL measured dataset'},
     'execution':steps,
     'errors_and_warnings':{
        'errors_encountered':[
          'experiments/run_all.py crashed with IndexError when launched outside the project root (cwd-relative dataset glob) - FIXED',
          'json.dumps TypeError on numpy arrays in run_full_6g_framework.py - FIXED'],
        'warnings_encountered':[
          'RuntimeWarning: overflow encountered in cast (float32 vs 1e99 sentinel in train_forecaster) - FIXED',
          'UserWarning: converting a tensor with requires_grad=True to a scalar (DQN loss logging) - FIXED',
          'streamlit use_container_width deprecation - FIXED']},
     'rl_baseline_original_env':{
        'provenance':'SIMULATION (src/rl_env.py, no capacity constraint)',
        'metrics':base.to_dict(orient='records'),
        'columns_explained':{'reward':'original utility function',
                             'latency':'ms, original latency model',
                             'efficiency':'served/required ratio'}},
     'forecaster':{'provenance':'SIMULATION on REAL data',
                   'protocol':'rotating blocked split (fixed)',
                   'metrics':fc.to_dict(orient='records'),
                   'original_protocol':(fc_orig.to_dict(orient='records') if fc_orig is not None else None)},
     'environment_config_original':{'users_per_step':1,'capacity_constraint':False,
                                    'actions':env.actions.tolist(),'trace_rows':int(len(env.a))},
     'metrics_not_implemented_in_original_project':NOT_IMPLEMENTED,
    }
    pathlib.Path('BASELINE_RESULTS.json').write_text(json.dumps(out,indent=2,default=str))

    rows=[]
    for r in base.to_dict(orient='records'):
        rows.append({'category':'rl_baseline_original_env','item':r['method'],
                     'metric':'reward','value':r['reward'],'unit':'utility','provenance':'SIMULATION'})
        rows.append({'category':'rl_baseline_original_env','item':r['method'],
                     'metric':'latency','value':r['latency'],'unit':'ms','provenance':'SIMULATION'})
        rows.append({'category':'rl_baseline_original_env','item':r['method'],
                     'metric':'efficiency','value':r['efficiency'],'unit':'ratio','provenance':'SIMULATION'})
    for r in fc.to_dict(orient='records'):
        for k in ['mae','rmse','r2','mae_mbps']:
            rows.append({'category':'forecaster','item':f"{r['split']}/{r['model']}",'metric':k,
                         'value':r[k],'unit':'Mbps' if 'mbps' in k else '-','provenance':'SIMULATION on REAL data'})
    for s in steps:
        rows.append({'category':'execution','item':s['step'],'metric':'wall_seconds',
                     'value':s['wall_seconds'],'unit':'s','provenance':'MEASURED'})
    for k,v in NOT_IMPLEMENTED.items():
        rows.append({'category':'not_implemented','item':k,'metric':'value','value':None,
                     'unit':'N/A','provenance':'UNAVAILABLE: '+v})
    pd.DataFrame(rows).to_csv('BASELINE_RESULTS.csv',index=False)
    print('\nwrote BASELINE_RESULTS.json and BASELINE_RESULTS.csv')
    print(f"  rows: {len(rows)} | unavailable metrics recorded: {len(NOT_IMPLEMENTED)}")

if __name__=='__main__': main()

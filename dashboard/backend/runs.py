"""Reproducibility: every dashboard experiment writes config + results with provenance."""
import json, os, pathlib, time, uuid, platform
import pandas as pd, torch

ROOT=pathlib.Path(__file__).resolve().parents[2]

def _out():
    """Where dashboard runs are saved. SIXG_RUNS_DIR redirects it, which keeps the
    test-suite's simulated button clicks from accumulating dozens of folders in
    results/ (85 had built up before this was added)."""
    return pathlib.Path(os.environ.get('SIXG_RUNS_DIR', ROOT/'results'/'dashboard_runs'))

OUT=_out()

def save(kind,config,metrics,seed=None,extra=None):
    OUT=_out(); OUT.mkdir(parents=True,exist_ok=True)
    rid=f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    d=OUT/rid; d.mkdir()
    cfg={'run_id':rid,'kind':kind,'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S'),
         'seed':seed,'config':config,
         'environment':{'python':platform.python_version(),'torch':torch.__version__,
                        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'},
         'model_version':_model_version()}
    (d/'experiment_config.json').write_text(json.dumps(cfg,indent=2,default=str))
    (d/'results.json').write_text(json.dumps(metrics,indent=2,default=str))
    pd.DataFrame([metrics] if isinstance(metrics,dict) else metrics).to_csv(d/'results.csv',index=False)
    if extra is not None and hasattr(extra,'to_csv'): extra.to_csv(d/'per_step.csv',index=False)
    return rid,d

def _model_version():
    p=ROOT/'models'/'forecaster.pt'
    return {'forecaster_mtime':time.strftime('%Y-%m-%dT%H:%M:%S',time.localtime(p.stat().st_mtime))} if p.exists() else {}

def listing(limit=25):
    OUT=_out()
    if not OUT.exists(): return pd.DataFrame()
    rows=[]
    for d in sorted(OUT.iterdir(),reverse=True)[:limit]:
        f=d/'experiment_config.json'
        if f.exists():
            c=json.loads(f.read_text())
            rows.append({'run_id':c['run_id'],'kind':c['kind'],'timestamp':c['timestamp'],
                         'seed':c.get('seed'),'path':str(d)})
    return pd.DataFrame(rows)

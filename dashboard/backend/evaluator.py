"""Metric comparison and improvement arithmetic.

Improvement direction is declared per metric; a metric with no meaningful direction
(fairness trade-offs aside, e.g. utilization) is still shown but flagged, and a metric
that is not modelled is never given a percentage.
"""
import numpy as np, pandas as pd
from .capabilities import provenance

# +1 : higher is better, -1 : lower is better, 0 : context-dependent
DIRECTION={'throughput_mbps':1,'latency_ms':-1,'p95_latency_ms':-1,'utilization':0,
           'fairness':1,'sla_violation_rate':-1,'energy_w':-1,'energy_eff_mbps_per_w':1,
           'satisfaction':1,'unmet_mbps':-1,'waste':-1,'reward':1}
LABEL={'throughput_mbps':'Throughput (Mbps)','latency_ms':'Mean latency (ms)',
       'p95_latency_ms':'P95 latency (ms)','utilization':'Resource utilization',
       'fairness':'Fairness (Jain)','sla_violation_rate':'SLA violation rate',
       'energy_w':'Site power (W)','energy_eff_mbps_per_w':'Energy efficiency (Mbps/W)',
       'satisfaction':'Demand satisfied','unmet_mbps':'Unmet demand (Mbps)',
       'waste':'Capacity waste','reward':'Composite reward'}

def improvement(base,new,metric):
    """Signed improvement in %, oriented so positive always means better."""
    d=DIRECTION.get(metric,0)
    if base in (None,0) or new is None or not np.isfinite(base) or not np.isfinite(new): return None
    if d==0: return None
    raw=100*(new-base)/abs(base)
    return raw if d>0 else -raw

def compare(base_metrics,new_metrics,oracle_metrics=None,
            base_label='Baseline',new_label='Proposed AI'):
    rows=[]
    for k,lab in LABEL.items():
        if k not in base_metrics or k not in new_metrics: continue
        imp=improvement(base_metrics[k],new_metrics[k],k)
        r={'Metric':lab,'metric_key':k,'Provenance':provenance(k),
           base_label:base_metrics[k],new_label:new_metrics[k],
           'Improvement %':imp,
           'Direction':{1:'higher is better',-1:'lower is better',0:'context-dependent'}[DIRECTION.get(k,0)]}
        if oracle_metrics is not None and k in oracle_metrics:
            r['Oracle bound']=oracle_metrics[k]
        rows.append(r)
    return pd.DataFrame(rows)

def unavailable_metrics(names):
    """Rows for requested-but-not-modelled quantities, so pages show them honestly."""
    from .capabilities import explain
    return pd.DataFrame([{'Metric':n,'Status':'UNAVAILABLE','Why':explain(n)} for n in names])

def cdf(values):
    v=np.sort(np.asarray(values,dtype=float))
    return v, np.arange(1,len(v)+1)/len(v)

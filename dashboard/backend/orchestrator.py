"""Slice orchestration: exposes the project's real decision (weights + discipline).

A service request is mapped onto the slice whose registered SLA targets it fits; the
orchestrator then reports what the real scheduler allocated to that slice. Node
selection / VNF placement / routing are NOT modelled (see capabilities.py).
"""
from src.sixg.slices import SLICES, SLA
from src.sixg import policies as P
from .simulator import single_decision

def match_slice(latency_ms,min_rate_frac):
    """Cheapest slice whose targets still satisfy the request; None if none can."""
    ok=[s for s in SLICES if SLA[s]['latency_ms']<=latency_ms and SLA[s]['min_rate_frac']>=min_rate_frac]
    if not ok: return None
    return min(ok,key=lambda s: SLA[s]['latency_ms'])

def orchestrate(df,seed=0,policy=None,**kw):
    pol=policy or P.with_discipline(P.demand_proportional,1)
    r=single_decision(df,pol,seed=seed,**kw)
    info=r['info']; per=[]
    for i,s in enumerate(SLICES):
        u=r['users'][r['users'].slice==s]
        per.append({'slice':s,'capacity_share':float(r['weights'][i]),
                    'assigned_mbps':float(r['weights'][i]*r['capacity_mbps']),
                    'users':int(len(u)),'demand_mbps':float(u.demand_mbps.sum()),
                    'allocated_mbps':float(u.allocated_mbps.sum()),
                    'served_mbps':float(info[f'thr_{s}']),
                    'satisfaction':float(info[f'sat_{s}']),
                    'sla_violation_rate':float(info[f'sla_{s}']),
                    'sla_latency_target_ms':SLA[s]['latency_ms'],
                    'sla_min_rate_frac':SLA[s]['min_rate_frac'],
                    'status':'MEETING SLA' if info[f'sla_{s}']<0.5 else 'SLA AT RISK'})
    return {'per_slice':per,'decision':r,'discipline':P.DISC_NAMES[r['discipline']]}

def admit(df,service,latency_ms,bandwidth_mbps,min_rate_frac=0.8,seed=0,**kw):
    """Map a service request to a slice and report what the real scheduler delivered."""
    s=match_slice(latency_ms,min_rate_frac)
    o=orchestrate(df,seed=seed,**kw)
    row=next((x for x in o['per_slice'] if x['slice']==s),None)
    if row is None:
        return {'admitted':False,'slice':None,'reason':
                f'No slice meets latency <= {latency_ms} ms with min-rate >= {min_rate_frac:.2f}. '
                f'Available targets: '+', '.join(f"{k} ({v['latency_ms']:.0f} ms, {v['min_rate_frac']:.2f})"
                                                 for k,v in SLA.items()),'orchestration':o}
    headroom=row['assigned_mbps']-row['allocated_mbps']
    return {'admitted':bandwidth_mbps<=max(headroom,0),'slice':s,'service':service,
            'requested_mbps':bandwidth_mbps,'slice_headroom_mbps':headroom,
            'estimated_latency_ms':float(o['decision']['info']['latency_ms']),
            'slice_sla_violation_rate':row['sla_violation_rate'],
            'slice_status':row['status'],'orchestration':o,
            'reason':('Fits in the slice\'s unused assigned capacity for this slot.'
                      if bandwidth_mbps<=max(headroom,0) else
                      f'Requested {bandwidth_mbps:,.0f} Mbps exceeds the slice headroom of {max(headroom,0):,.0f} Mbps this slot.')}

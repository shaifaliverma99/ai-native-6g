"""Topology derived from the actual simulated slot.

HONEST SCOPE: the simulator is a SINGLE CELL. There are no physical edge or cloud
tiers, no multiple base stations and no links with capacities. The graph below is the
LOGICAL structure that is simulated: one core/scheduler, one node per slice, and the
real users of the current slot attached to their slice, sized by the capacity the real
scheduler gave them.
"""
from src.sixg.slices import SLICES
from .simulator import single_decision

def build(df,policy,seed=0,max_users=60,**kw):
    r=single_decision(df,policy,seed=seed,**kw)
    u=r['users'].copy()
    if len(u)>max_users: u=u.nlargest(max_users,'demand_mbps')
    nodes=[{'id':'CORE','kind':'core','label':'6G CORE / SCHEDULER',
            'x':0.0,'y':2.0,'size':30,
            'hover':f"capacity {r['capacity_mbps']:,.0f} Mbps<br>discipline {r['discipline']}"}]
    edges=[]
    xs={s:(i-1)*2.4 for i,s in enumerate(SLICES)}
    for i,s in enumerate(SLICES):
        sub=u[u.slice==s]
        nodes.append({'id':s,'kind':'slice','label':f'SLICE {s}','x':xs[s],'y':1.0,'size':24,
                      'hover':(f"share {r['weights'][i]:.2f} of capacity<br>"
                               f"users {len(sub)}<br>allocated {sub.allocated_mbps.sum():,.0f} Mbps")})
        edges.append(('CORE',s,float(r['weights'][i])))
        n=max(len(sub),1)
        for j,(_,row) in enumerate(sub.iterrows()):
            uid=f"{s}-u{int(row.user)}"
            nodes.append({'id':uid,'kind':'ue','slice':s,
                          'x':xs[s]+(j-n/2)*(1.9/max(n,1)),'y':0.0,
                          'size':float(row.allocated_mbps),
                          'label':'','hover':(f"user {int(row.user)} ({s})<br>"
                                   f"demand {row.demand_mbps:,.0f} Mbps<br>"
                                   f"allocated {row.allocated_mbps:,.0f} Mbps<br>"
                                   f"served {row.served_mbps:,.0f} Mbps<br>"
                                   f"signal {row.signal_dbm:.0f} dBm")})
            edges.append((s,uid,float(row.allocated_mbps)))
    return {'nodes':nodes,'edges':edges,'decision':r}

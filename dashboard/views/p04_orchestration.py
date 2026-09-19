import streamlit as st, pandas as pd
from dashboard.backend import orchestrator as O
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls
from src.sixg.slices import SLICES, SLA

TITLE='AI Network Orchestration'

def render(df):
    st.caption('Slice classes and their targets come from `src/sixg/slices.py`; the allocation '
               'shown is what the project\'s real scheduler assigned for this slot.')
    cfg=network_controls('orc',inline=True)
    seed=st.number_input('Seed',0,9999,0,1,key='orc_seed')

    st.subheader('Slice registry (data-derived classes, design SLA targets)')
    st.dataframe(pd.DataFrame([{'slice':s,'latency_target_ms':SLA[s]['latency_ms'],
                                'min_rate_frac':SLA[s]['min_rate_frac']} for s in SLICES]),
                 width='stretch',hide_index=True)

    st.subheader('Service request → orchestration decision')
    c=st.columns(4)
    svc=c[0].selectbox('Service type',['URLLC control loop','Video streaming (eMBB)',
                                       'Sensor telemetry (mMTC)','Custom'])
    pre={'URLLC control loop':(10.0,50.0,0.95),'Video streaming (eMBB)':(50.0,2000.0,0.80),
         'Sensor telemetry (mMTC)':(200.0,20.0,0.50),'Custom':(50.0,500.0,0.80)}[svc]
    lat=c[1].number_input('Latency requirement (ms)',1.0,500.0,pre[0],1.0)
    bw=c[2].number_input('Bandwidth requirement (Mbps)',1.0,20000.0,pre[1],10.0)
    rel=c[3].slider('Reliability / min-rate fraction',0.1,1.0,pre[2],0.05)
    st.caption('Compute requirement is not accepted as an input: this project has no compute model.')

    if st.button('⚙ RUN ORCHESTRATION',type='primary'):
        st.session_state['orc']=O.admit(df,svc,lat,bw,rel,seed=seed,**cfg)
    if 'orc' not in st.session_state:
        st.info('No orchestration decision yet — set a service request and press **RUN ORCHESTRATION**.')
        return
    a=st.session_state['orc']; o=a['orchestration']; dec=o['decision']

    c=st.columns(5)
    M.status(c[0],'Admission',bool(a['admitted']),'ADMITTED','REJECTED')
    M.kpi(c[1],'Selected slice',a['slice'] or 'none',' ',None,'{}')
    M.kpi(c[2],'Discipline',o['discipline'],'',None,'{}')
    M.kpi(c[3],'Estimated latency',a.get('estimated_latency_ms',float('nan')),'ms','latency_ms','{:,.1f}')
    M.kpi(c[4],'Slice SLA violations',100*a.get('slice_sla_violation_rate',0),'%','sla_violation_rate','{:,.1f}')
    st.write(f"**Decision rationale.** {a['reason']}")
    st.caption(f"Slice capacity shares this slot: "
               f"eMBB {dec['weights'][0]:.2f} · URLLC {dec['weights'][1]:.2f} · "
               f"mMTC {dec['weights'][2]:.2f} · cell capacity {dec['capacity_mbps']/1000:,.2f} Gbps")
    st.caption('Node selection / VNF placement / routing are not part of the decision — '
               'this project does not model them.')

    st.subheader('Per-slice orchestration state')
    ps=pd.DataFrame(o['per_slice'])
    st.dataframe(ps.round(3),width='stretch',hide_index=True)
    cols=st.columns(3)
    for col,row in zip(cols,o['per_slice']):
        col.markdown(f"### {row['slice']}")
        col.metric('Capacity share',f"{100*row['capacity_share']:.0f} %")
        col.metric('Served',f"{row['served_mbps']/1000:,.2f} Gbps")
        col.metric('Demand satisfied',f"{100*row['satisfaction']:.1f} %")
        col.metric('SLA violation',f"{100*row['sla_violation_rate']:.1f} %")
        (col.success if row['status']=='MEETING SLA' else col.error)(f"STATUS: {row['status']}")
    st.plotly_chart(C.slice_shares(o['per_slice']),width='stretch')
    st.code('User -> Slice (SLA match) -> AI orchestrator (weights x discipline) -> '
            'capacity allocation -> measured QoS -> next observation',language='text')
    M.unavailable_section(['vnf_placement','routing','edge_capacity','cloud_capacity'],
                          'Orchestration functions not modelled')

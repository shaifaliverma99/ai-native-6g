import streamlit as st, pandas as pd
from dashboard.backend import simulator as S, resource_manager as RM
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls

TITLE='Intelligent Resource Management'

def render(df):
    st.caption('Allocations below are produced by the project\'s real scheduler '
               '(`src/sixg/policies.py` + `src/sixg/env.py`) for one decision epoch.')
    cfg=network_controls('rm',inline=True,show_advanced=True)
    pol=st.selectbox('Resource-management policy',list(RM.catalogue()),
                     index=list(RM.catalogue()).index(RM.PROPOSED_NAME))
    seed=st.number_input('Seed',0,9999,0,1,key='rm_seed')
    before=S.single_decision(df,RM.baseline(),seed=seed,**cfg)
    after=S.single_decision(df,RM.catalogue()[pol],seed=seed,**cfg)

    M.kpi_row([
      {'label':'Cell capacity','value':after['capacity_mbps']/1000,'unit':'Gbps','metric':'bandwidth_alloc_mbps','fmt':'{:,.2f}'},
      {'label':'Allocated','value':after['users'].allocated_mbps.sum()/1000,'unit':'Gbps','metric':'bandwidth_alloc_mbps','fmt':'{:,.2f}'},
      {'label':'Served','value':after['info']['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
      {'label':'Utilization','value':100*after['info']['utilization'],'unit':'%','metric':'utilization','fmt':'{:,.1f}'},
      {'label':'Site power','value':after['info']['energy_w'],'unit':'W','metric':'energy_w','fmt':'{:,.0f}'},
    ])

    st.subheader('Allocation before AI  vs  after AI')
    c=st.columns(2)
    for col,(name,r) in zip(c,[('Before AI — static equal split',before),(f'After AI — {pol}',after)]):
        with col:
            st.markdown(f'**{name}**')
            i=r['info']
            st.metric('Served',f"{i['throughput_mbps']/1000:,.2f} Gbps")
            st.metric('Mean latency',f"{i['latency_ms']:,.1f} ms")
            st.metric('SLA violations',f"{100*i['sla_violation_rate']:,.1f} %")
            st.metric('Fairness (Jain)',f"{i['fairness']:,.3f}")
            st.metric('Utilization',f"{100*i['utilization']:,.1f} %")

    st.subheader('Per-slice allocation')
    from src.sixg.slices import SLICES
    rows=[]
    for i,s in enumerate(SLICES):
        ua=after['users'][after['users'].slice==s]; ub=before['users'][before['users'].slice==s]
        rows.append({'slice':s,'users':len(ua),
                     'demand_mbps':ua.demand_mbps.sum(),
                     'assigned_mbps':after['weights'][i]*after['capacity_mbps'],
                     'allocated_before_mbps':ub.allocated_mbps.sum(),
                     'allocated_mbps':ua.allocated_mbps.sum(),
                     'served_mbps':after['info'][f'thr_{s}'],
                     'satisfaction':after['info'][f'sat_{s}'],
                     'sla_violation_rate':after['info'][f'sla_{s}']})
    ps=pd.DataFrame(rows)
    st.dataframe(ps.round(3),width='stretch',hide_index=True)
    st.plotly_chart(C.slice_shares(ps),width='stretch')

    st.subheader('Per-user resource assignment')
    u=after['users'].copy()
    u['qos']=['MEETING' if x>=0.8 else 'AT RISK' for x in u.satisfaction]
    show=u[['user','slice','demand_mbps','signal_dbm','spectral_eff_rel','allocated_mbps','served_mbps','satisfaction','qos']]
    st.dataframe(show.round(3),width='stretch',hide_index=True,height=320)
    st.download_button('⬇ Download allocation table (CSV)',show.to_csv(index=False),
                       file_name='resource_allocation.csv',mime='text/csv')
    st.plotly_chart(C.stacked_allocation(u.head(40)),width='stretch')
    st.caption('Bandwidth is the only resource this scheduler allocates.')
    M.unavailable_section(['cpu_allocation','memory_allocation','edge_capacity','cloud_capacity',
                           'spectral_efficiency_bps_hz','vnf_placement'],
                          'Resource dimensions not modelled')

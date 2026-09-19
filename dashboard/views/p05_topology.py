import streamlit as st
from dashboard.backend import topology as T, resource_manager as RM
from dashboard.components import metrics as M
from dashboard.components.topology_view import render as render_topo
from dashboard.components.controls import network_controls

TITLE='Network Topology'

def render(df):
    st.warning('**Scope:** the simulator is a **single cell**. There are no physical edge or '
               'cloud tiers, no multiple base stations and no link capacities. The graph below is '
               'the *logical* structure that is actually simulated: one scheduler, one node per '
               'slice, and the real users of the current slot sized by the capacity the scheduler '
               'gave them.')
    cfg=network_controls('topo',inline=True,show_advanced=False)
    c=st.columns(3)
    pol=c[0].selectbox('Policy',list(RM.catalogue()),
                       index=list(RM.catalogue()).index(RM.PROPOSED_NAME),key='topo_pol')
    seed=c[1].number_input('Seed',0,9999,0,1,key='topo_seed')
    mx=c[2].slider('Max users drawn',10,80,30,5,key='topo_mx')
    topo=T.build(df,RM.catalogue()[pol],seed=seed,max_users=mx,**cfg)
    d=topo['decision']
    M.kpi_row([
      {'label':'Cell capacity','value':d['capacity_mbps']/1000,'unit':'Gbps','metric':'bandwidth_alloc_mbps','fmt':'{:,.2f}'},
      {'label':'Users drawn','value':min(mx,cfg['users']),'unit':'','metric':None,'fmt':'{:,.0f}'},
      {'label':'eMBB share','value':100*d['weights'][0],'unit':'%','metric':'slice_weights','fmt':'{:,.0f}'},
      {'label':'URLLC share','value':100*d['weights'][1],'unit':'%','metric':'slice_weights','fmt':'{:,.0f}'},
      {'label':'mMTC share','value':100*d['weights'][2],'unit':'%','metric':'slice_weights','fmt':'{:,.0f}'},
    ])
    st.plotly_chart(render_topo(topo),width='stretch')
    st.caption('Marker size = capacity allocated to that user this slot. Hover for demand, '
               'allocation, served rate and signal strength (all from the real trace / real scheduler).')
    M.unavailable_section(['mobility','interference','routing','edge_capacity','cloud_capacity'],
                          'Topology features not modelled')

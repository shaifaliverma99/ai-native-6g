import streamlit as st, pandas as pd
from dashboard.backend import simulator as S, resource_manager as RM
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls
from src.sixg.slices import SLICES

TITLE='AI Feedback Loop'

STAGES=[('NETWORK','Users drawn from the Zenodo trace for this slot'),
        ('MONITORING','Per-user demand, latency and signal are read'),
        ('NETWORK STATE','Aggregated into the 15-dim observation'),
        ('AI ANALYTICS','Slice demand shares and channel quality computed'),
        ('AI DECISION','Capacity shares + intra-slice discipline chosen'),
        ('RESOURCE MANAGEMENT','Capacity allocated per user under sum(b) <= C'),
        ('NETWORK ORCHESTRATION','Per-slice assignment with bounded overbooking'),
        ('NETWORK','Served rates, latency, power realised'),
        ('FEEDBACK','Utilisation, fairness and unmet demand feed the next observation')]

def render(df):
    st.caption('This page walks one real closed-loop iteration. Each stage shows the actual '
               'values the project computes at that point.')
    cfg=network_controls('fb',inline=True,show_advanced=False)
    seed=st.number_input('Seed',0,9999,0,1,key='fb_seed')
    step=st.slider('Loop stage',1,len(STAGES),len(STAGES),1)
    for i,(name,desc) in enumerate(STAGES,1):
        mark='➡️' if i==step else ('✅' if i<step else '▫️')
        st.markdown(f"{mark} **{i}. {name}** — {desc}" if i<=step else
                    f"<span style='color:#a8a7a2'>{mark} {i}. {name} — {desc}</span>",
                    unsafe_allow_html=True)
    st.divider()

    state=S.slot_state(df,seed=seed,**cfg)
    dec=S.single_decision(df,RM.proposed(),seed=seed,**cfg)
    info=dec['info']
    if step>=3:
        st.subheader('Network state (monitoring output)')
        st.dataframe(state['per_slice'].round(3),width='stretch',hide_index=True)
    if step>=5:
        st.subheader('AI decision')
        c=st.columns(4)
        for i,s in enumerate(SLICES): M.kpi(c[i],f'{s} share',100*dec['weights'][i],'%','slice_weights','{:,.0f}')
        from src.sixg import policies as P
        M.kpi(c[3],'Discipline',P.DISC_NAMES[dec['discipline']],'','discipline','{}')
    if step>=6:
        st.subheader('Action taken — per-user allocation')
        st.dataframe(dec['users'][['user','slice','demand_mbps','allocated_mbps','served_mbps','satisfaction']]
                     .head(25).round(3),width='stretch',hide_index=True)
    if step>=8:
        st.subheader('Resulting performance')
        M.kpi_row([
          {'label':'Throughput','value':info['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
          {'label':'Latency','value':info['latency_ms'],'unit':'ms','metric':'latency_ms','fmt':'{:,.1f}'},
          {'label':'SLA violations','value':100*info['sla_violation_rate'],'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
          {'label':'Energy eff.','value':info['energy_eff_mbps_per_w'],'unit':'Mbps/W','metric':'energy_eff_mbps_per_w','fmt':'{:,.2f}'},
          {'label':'Reward','value':dec['reward'],'unit':'','metric':'reward','fmt':'{:,.4f}'},
        ])
    if step>=9:
        st.subheader('Feedback carried into the next observation')
        st.dataframe(pd.DataFrame([{'fed_back':'utilization','value':round(info['utilization'],4)},
                                   {'fed_back':'fairness','value':round(info['fairness'],4)},
                                   {'fed_back':'per-slice unmet fraction','value':'see obs vector'}]),
                     width='stretch',hide_index=True)
        _,trace,_=S.evaluate(df,RM.proposed(),episodes=1,seed=seed,**cfg)
        st.plotly_chart(C.series(trace,'step',['reward'],'reward','decision epoch'),width='stretch')
        st.info('The loop is **reactive**: the controller sees the current slot before allocating. '
                'Switch Observability to *blind* (Advanced) for the proactive formulation, where '
                'capacity must be committed before the slot\'s traffic is known.')

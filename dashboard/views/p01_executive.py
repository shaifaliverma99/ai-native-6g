import streamlit as st
from dashboard.backend import simulator as S, resource_manager as RM, hardware as HW, evaluator as E
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls, episodes_seed
from src.sixg.slices import SLICES

TITLE='Executive Dashboard'

def render(df):
    st.subheader('Network status')
    cfg=network_controls('exec')
    ep,sd=episodes_seed('exec')
    with st.spinner('Running the project simulator…'):
        mp,trace,econf=S.evaluate(df,RM.proposed(),episodes=ep,seed=sd,**cfg)
        mb,_,_=S.evaluate(df,RM.baseline(),episodes=ep,seed=sd,**cfg)
        mo,_,_=S.evaluate(df,RM.oracle(),episodes=ep,seed=sd,**cfg)
    g=HW.gpu(); h=HW.host()
    c=st.columns(5)
    M.status(c[0],'Network status',True,'ONLINE')
    M.status(c[1],'Proposed scheduler',True,'RULE-BASED')
    M.kpi(c[2],'Users',cfg['users'],'',None,'{:,.0f}')
    M.kpi(c[3],'Active slices',len(SLICES),'',None,'{:,.0f}',
          help_text='Fixed at 3 by the data-derived mapping')
    M.kpi(c[4],'Traffic load',cfg['load_factor'],'x',None,'{:.1f}')

    c=st.columns(5)
    M.kpi(c[0],'Cell capacity',econf['capacity_mbps']/1000,'Gbps',None,'{:,.2f}')
    M.kpi(c[1],'Offered demand',mp['throughput_mbps']/max(mp['satisfaction'],1e-9)/1000,'Gbps','demand_mbps','{:,.2f}')
    M.kpi(c[2],'Host CPU',h['cpu_percent'] if h['cpu_percent'] is not None else 'n/a','%',None,'{:.1f}')
    M.kpi(c[3],'Host RAM used',h['ram_used_percent'] if h['ram_used_percent'] is not None else 'n/a','%',None,'{:.1f}')
    M.kpi(c[4],'GPU',g['name'] if g['available'] else 'CPU only','',None,'{}')
    st.caption('Host CPU/RAM/GPU are real measurements of **this machine**, not of the simulated '
               'network — the simulator itself is NumPy on CPU.')

    st.subheader('Key performance indicators')
    gain=E.improvement(mb['reward'],mp['reward'],'reward')
    gap=100*(mo['reward']-mp['reward'])/mp['reward'] if mp['reward'] else None
    M.kpi_row([
      {'label':'Throughput','value':mp['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
      {'label':'Average latency','value':mp['latency_ms'],'unit':'ms','metric':'latency_ms','fmt':'{:,.1f}'},
      {'label':'P95 latency','value':mp['p95_latency_ms'],'unit':'ms','metric':'p95_latency_ms','fmt':'{:,.1f}'},
      {'label':'Resource utilization','value':100*mp['utilization'],'unit':'%','metric':'utilization','fmt':'{:,.1f}'},
      {'label':'Energy efficiency','value':mp['energy_eff_mbps_per_w'],'unit':'Mbps/W','metric':'energy_eff_mbps_per_w','fmt':'{:,.2f}'},
      {'label':'QoS satisfaction','value':100*(1-mp['sla_violation_rate']),'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
      {'label':'SLA violations','value':100*mp['sla_violation_rate'],'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
      {'label':'Fairness (Jain)','value':mp['fairness'],'unit':'','metric':'fairness','fmt':'{:,.3f}'},
      {'label':'Demand served','value':100*mp['satisfaction'],'unit':'%','metric':'satisfaction','fmt':'{:,.1f}'},
      {'label':'Reward gain vs baseline','value':gain if gain is not None else 'n/a','unit':'% reward','metric':'reward','fmt':'{:+,.1f}'},
      {'label':'Gap to oracle bound','value':gap if gap is not None else 'n/a','unit':'% reward','metric':'reward','fmt':'{:+,.2f}'},
      {'label':'Packet loss','value':None,'metric':'packet_loss'},
      {'label':'CPU allocation','value':None,'metric':'cpu_allocation'},
      {'label':'Edge capacity','value':None,'metric':'edge_capacity'},
      {'label':'Cloud capacity','value':None,'metric':'cloud_capacity'},
      {'label':'Spectral eff. (b/s/Hz)','value':None,'metric':'spectral_efficiency_bps_hz'},
    ])
    M.provenance_legend()

    st.subheader('Live telemetry — one point per allocation decision')
    g0=trace[trace.episode==0]
    t1,t2,t3=st.tabs(['Throughput','SLA violations','Utilization'])
    with t1: st.plotly_chart(C.series(g0.assign(step=g0['step']),'step',['throughput_mbps'],'Mbps','decision epoch'),width='stretch')
    with t2: st.plotly_chart(C.series(g0,'step',['sla_violation_rate'],'fraction of users','decision epoch'),width='stretch')
    with t3: st.plotly_chart(C.series(g0,'step',['utilization'],'fraction of capacity','decision epoch'),width='stretch')

    st.subheader('Baseline vs proposed scheduler vs oracle bound')
    cmp=E.compare(mb,mp,mo,base_label='Baseline (equal split)',new_label='Proposed (rule-based)')
    st.dataframe(cmp.drop(columns=['metric_key']).round(4),width='stretch',hide_index=True)
    st.caption('Percentage improvement is oriented so positive always means better; '
               'context-dependent metrics (e.g. utilization) are left blank on purpose. '
               'The proposed scheduler is a demand-proportional rule with channel-aware scheduling, '
               'not a learned model. The oracle bound is the best of all 112 actions at every step, '
               'so it shows how much improvement was achievable; the DQN and PPO results are on the '
               'research-results page.')

import streamlit as st
from dashboard.backend import simulator as S, resource_manager as RM, evaluator as E, experiments as X
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls, episodes_seed

TITLE='Performance Analysis'

def render(df):
    st.caption('Baseline vs proposed AI, computed live, plus the saved experiment tables.')
    cfg=network_controls('perf',inline=True)
    ep,sd=episodes_seed('perf',default_ep=8)
    if st.button('▶ RUN COMPARISON',type='primary'):
        with st.spinner('Running baseline, proposed and oracle…'):
            mb,tb,_=S.evaluate(df,RM.baseline(),episodes=ep,seed=sd,**cfg)
            ma,ta,_=S.evaluate(df,RM.proposed(),episodes=ep,seed=sd,**cfg)
            mo,to,_=S.evaluate(df,RM.oracle(),episodes=max(2,ep//2),seed=sd,**cfg)
        st.session_state['perf']=(mb,ma,mo,tb,ta,to)
    if 'perf' not in st.session_state:
        st.info('Comparison has not been executed yet — press **RUN COMPARISON**.')
    else:
        mb,ma,mo,tb,ta,to=st.session_state['perf']
        cmp=E.compare(mb,ma,mo,base_label='Baseline',new_label='Proposed AI')
        st.subheader('Metric comparison with percentage improvement')
        st.dataframe(cmp.drop(columns=['metric_key']).round(4),width='stretch',hide_index=True)
        st.download_button('⬇ Download comparison (CSV)',cmp.to_csv(index=False),
                           file_name='performance_comparison.csv',mime='text/csv')
        st.subheader('Bar comparison (one panel per measure)')
        st.plotly_chart(C.panels([
          {'title':'Throughput (Gbps)','x':['base','AI','oracle'],
           'y':[mb['throughput_mbps']/1000,ma['throughput_mbps']/1000,mo['throughput_mbps']/1000],
           'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'Latency (ms)','x':['base','AI','oracle'],
           'y':[mb['latency_ms'],ma['latency_ms'],mo['latency_ms']],'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'SLA violations','x':['base','AI','oracle'],
           'y':[mb['sla_violation_rate'],ma['sla_violation_rate'],mo['sla_violation_rate']],'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'Energy eff. (Mbps/W)','x':['base','AI','oracle'],
           'y':[mb['energy_eff_mbps_per_w'],ma['energy_eff_mbps_per_w'],mo['energy_eff_mbps_per_w']],'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'Fairness (Jain)','x':['base','AI','oracle'],
           'y':[mb['fairness'],ma['fairness'],mo['fairness']],'colors':[C.S[0],C.S[2],C.S[1]]},
        ]),width='stretch')
        st.subheader('Distributions across decision epochs (CDF)')
        met=st.selectbox('Metric',['throughput_mbps','latency_ms','sla_violation_rate','utilization','fairness'])
        st.plotly_chart(C.cdf({'Baseline':tb[met],'Proposed AI':ta[met],'Oracle':to[met]},met),
                        width='stretch')
        st.subheader('Time series')
        t=ta[ta.episode==0]
        st.plotly_chart(C.series(t,'step',[met],met,'decision epoch'),width='stretch')
        M.unavailable_section(['packet_loss'],'Metrics requested but not modelled')

    st.divider()
    st.subheader('Saved experiment tables')
    for name in ['table3_baselines.csv','table3_drl.csv','table_reward_ablation.csv']:
        d=X.get(name)
        st.markdown(f"**{X.TABLES[name]}** · `results/{name}`")
        if d is None: st.warning('Not available — run `python experiments/run_all.py --stage all`')
        else: st.dataframe(d.round(4),width='stretch',hide_index=True)

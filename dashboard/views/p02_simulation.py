import streamlit as st, pandas as pd
from dashboard.backend import simulator as S, resource_manager as RM, evaluator as E, runs as RU
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls, episodes_seed

TITLE='Live 6G Network Simulation'

def render(df):
    st.caption('Controls drive the real simulator (`src/sixg/env.py`). Buttons execute the '
               'project\'s actual resource-management and orchestration code — nothing here is scripted.')
    cfg=network_controls('sim',inline=True)
    ep,sd=episodes_seed('sim')
    c=st.columns(4)
    run_base=c[0].button('▶ RUN BASELINE',width='stretch')
    run_ai=c[1].button('🤖 RUN AI OPTIMIZATION',type='primary',width='stretch')
    run_full=c[2].button('⚙ RUN FULL SIMULATION',width='stretch')
    reset=c[3].button('↺ RESET SIMULATION',width='stretch')
    if reset: st.session_state.pop('sim_res',None); st.session_state.pop('sim_run',None)

    def go(which):
        out={}
        with st.spinner('Executing the project pipeline…'):
            if which in ('base','full'):
                out['base']=S.evaluate(df,RM.baseline(),episodes=ep,seed=sd,**cfg)
            if which in ('ai','full'):
                out['ai']=S.evaluate(df,RM.proposed(),episodes=ep,seed=sd,**cfg)
            if which=='full':
                out['oracle']=S.evaluate(df,RM.oracle(),episodes=max(2,ep//2),seed=sd,**cfg)
        st.session_state['sim_res']=out; st.session_state['sim_run']=which
        m=(out.get('ai') or out.get('base'))[0]
        rid,_=RU.save(f'simulation_{which}',{**cfg,'episodes':ep,'seed':sd},m,seed=sd,
                      extra=(out.get('ai') or out.get('base'))[1])
        st.session_state['sim_rid']=rid

    if run_base: go('base')
    if run_ai: go('ai')
    if run_full: go('full')

    if 'sim_res' not in st.session_state:
        st.info('Experiment has not been executed yet. Choose a configuration and press '
                '**RUN AI OPTIMIZATION** (or **RUN FULL SIMULATION** to include the oracle bound).')
        return

    out=st.session_state['sim_res']
    st.success(f"Run complete · saved to `results/dashboard_runs/{st.session_state.get('sim_rid','')}` "
               f"(experiment_config.json + results.json + results.csv)")
    mb=out['base'][0] if 'base' in out else None
    ma=out['ai'][0] if 'ai' in out else None
    mo=out['oracle'][0] if 'oracle' in out else None

    if ma is not None:
        M.kpi_row([
          {'label':'Throughput','value':ma['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
          {'label':'Latency','value':ma['latency_ms'],'unit':'ms','metric':'latency_ms','fmt':'{:,.1f}'},
          {'label':'Utilization','value':100*ma['utilization'],'unit':'%','metric':'utilization','fmt':'{:,.1f}'},
          {'label':'SLA violations','value':100*ma['sla_violation_rate'],'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
          {'label':'Fairness','value':ma['fairness'],'unit':'','metric':'fairness','fmt':'{:,.3f}'},
        ])
    if ma is not None and mb is None:
        st.subheader('AI optimization result')
        st.dataframe(pd.DataFrame([{'Metric':k,'Value':round(v,4)} for k,v in ma.items()]),
                     width='stretch',hide_index=True)
        st.caption('Run **RUN BASELINE** or **RUN FULL SIMULATION** for a side-by-side comparison.')
    if mb is not None and ma is not None:
        st.subheader('Before optimization  vs  after AI optimization')
        cmp=E.compare(mb,ma,mo,base_label='Before (static split)',new_label='After AI')
        st.dataframe(cmp.drop(columns=['metric_key']).round(4),width='stretch',hide_index=True)
        st.plotly_chart(C.panels([
            {'title':'Throughput (Gbps)','x':['before','after']+(['oracle'] if mo else []),
             'y':[mb['throughput_mbps']/1000,ma['throughput_mbps']/1000]+([mo['throughput_mbps']/1000] if mo else []),
             'colors':[C.S[0],C.S[2]]+([C.S[1]] if mo else [])},
            {'title':'Latency (ms)','x':['before','after']+(['oracle'] if mo else []),
             'y':[mb['latency_ms'],ma['latency_ms']]+([mo['latency_ms']] if mo else []),
             'colors':[C.S[0],C.S[2]]+([C.S[1]] if mo else [])},
            {'title':'SLA violation rate','x':['before','after']+(['oracle'] if mo else []),
             'y':[mb['sla_violation_rate'],ma['sla_violation_rate']]+([mo['sla_violation_rate']] if mo else []),
             'colors':[C.S[0],C.S[2]]+([C.S[1]] if mo else [])},
            {'title':'Energy eff. (Mbps/W)','x':['before','after']+(['oracle'] if mo else []),
             'y':[mb['energy_eff_mbps_per_w'],ma['energy_eff_mbps_per_w']]+([mo['energy_eff_mbps_per_w']] if mo else []),
             'colors':[C.S[0],C.S[2]]+([C.S[1]] if mo else [])},
            {'title':'Fairness (Jain)','x':['before','after']+(['oracle'] if mo else []),
             'y':[mb['fairness'],ma['fairness']]+([mo['fairness']] if mo else []),
             'colors':[C.S[0],C.S[2]]+([C.S[1]] if mo else [])},
        ]),width='stretch')
        st.caption('Separate panels rather than one chart with two y-scales, since the measures '
                   'have different units.')
    if mo is not None and ma is not None:
        gap=100*(mo['reward']-ma['reward'])/ma['reward']
        st.info(f"Remaining headroom to the per-step oracle: **{gap:+.2f}%** of composite reward. "
                f"The oracle evaluates every action's true outcome before committing, so it is a "
                f"bound, not a deployable policy.")
    M.unavailable_section(['packet_loss','cpu_allocation','memory_allocation','edge_capacity','cloud_capacity'],
                          'Simulation controls/metrics not modelled')

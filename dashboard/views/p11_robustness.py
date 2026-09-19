import streamlit as st, pandas as pd
from dashboard.backend import experiments as X, simulator as S, resource_manager as RM
from dashboard.components import charts as C

TITLE='Robustness & Scalability'

LOADS=[('low (0.5x)',0.5),('medium (1.0x)',1.0),('high (1.5x)',1.5),('very high (2.5x)',2.5)]
USERS=[10,50,100,200,400]

def render(df):
    st.caption('Traffic-regime robustness and user scalability, measured on the real simulator. '
               'The simulator supports up to a few hundred concurrent users per slot; beyond that '
               'the trace itself limits how many distinct rows a slot can draw.')
    t1,t2,t3=st.tabs(['Saved results','Traffic robustness (live)','User scalability (live)'])

    with t1:
        for name in ['table5_generalization.csv','table_scalability.csv']:
            d=X.get(name)
            st.markdown(f"**{X.TABLES[name]}** · `results/{name}`")
            if d is None:
                st.warning('Not available — run the corresponding stage.')
                if st.button(f'▶ RUN {name.split("_")[1].split(".")[0].upper()} STAGE',key=f'r{name}'):
                    stage='generalization' if 'generalization' in name else 'scalability'
                    rc,out,err=X.run_stage(stage); st.code(out[-3000:] or err[-2000:]); st.rerun()
            else:
                st.dataframe(d.round(4),width='stretch',hide_index=True)
                st.download_button(f'⬇ {name}',d.to_csv(index=False),file_name=name,mime='text/csv',key=f'd{name}')
        sc=X.get('table_scalability.csv')
        if sc is not None:
            st.plotly_chart(C.panels([
              {'title':'Decision latency (ms)','x':list(sc.users),'y':list(sc.ms_per_decision)},
              {'title':'Reward','x':list(sc.users),'y':list(sc.reward)},
              {'title':'SLA violation rate','x':list(sc.users),'y':list(sc.sla_violation_rate)},
            ]),width='stretch')
            st.caption('Separate panels — decision latency and reward share no common scale.')

    with t2:
        ep=st.slider('Episodes per condition',1,10,3,1,key='rob_ep')
        if st.button('▶ RUN TRAFFIC ROBUSTNESS',type='primary'):
            rows=[]; bar=st.progress(0.0)
            for i,(name,lf) in enumerate(LOADS):
                mb,_,_=S.evaluate(df,RM.baseline(),episodes=ep,seed=0,load_factor=lf)
                ma,_,_=S.evaluate(df,RM.proposed(),episodes=ep,seed=0,load_factor=lf)
                rows.append({'condition':name,'baseline_reward':mb['reward'],'ai_reward':ma['reward'],
                             'ai_throughput_mbps':ma['throughput_mbps'],'ai_latency_ms':ma['latency_ms'],
                             'ai_sla_violation_rate':ma['sla_violation_rate'],
                             'ai_utilization':ma['utilization'],'ai_fairness':ma['fairness'],
                             'ai_energy_eff':ma['energy_eff_mbps_per_w']})
                bar.progress((i+1)/len(LOADS))
            st.session_state['rob']=pd.DataFrame(rows)
        if 'rob' in st.session_state:
            d=st.session_state['rob']
            st.dataframe(d.round(4),width='stretch',hide_index=True)
            st.plotly_chart(C.before_after(list(d.condition),list(d.baseline_reward),list(d.ai_reward),
                                           'Baseline','Proposed AI','mean reward'),width='stretch')
        else: st.info('Not executed yet.')

    with t3:
        ep=st.slider('Episodes per scale',1,6,2,1,key='sc_ep')
        if st.button('▶ RUN USER SCALABILITY',type='primary'):
            import time
            rows=[]; bar=st.progress(0.0)
            for i,k in enumerate(USERS):
                t0=time.perf_counter()
                m,tr,conf=S.evaluate(df,RM.proposed(),episodes=ep,seed=0,users=k)
                dt=time.perf_counter()-t0; steps=max(len(tr),1)
                rows.append({'users':k,'capacity_mbps':conf['capacity_mbps'],'reward':m['reward'],
                             'throughput_mbps':m['throughput_mbps'],'latency_ms':m['latency_ms'],
                             'utilization':m['utilization'],'sla_violation_rate':m['sla_violation_rate'],
                             'energy_eff_mbps_per_w':m['energy_eff_mbps_per_w'],
                             'ms_per_decision':1000*dt/steps})
                bar.progress((i+1)/len(USERS))
            st.session_state['scal']=pd.DataFrame(rows)
        if 'scal' in st.session_state:
            d=st.session_state['scal']
            st.dataframe(d.round(4),width='stretch',hide_index=True)
            st.plotly_chart(C.panels([
              {'title':'ms per decision','x':list(d.users),'y':list(d.ms_per_decision)},
              {'title':'Throughput (Mbps)','x':list(d.users),'y':list(d.throughput_mbps)},
              {'title':'SLA violation rate','x':list(d.users),'y':list(d.sla_violation_rate)},
            ]),width='stretch')
            st.download_button('⬇ Download scalability (CSV)',d.to_csv(index=False),
                               file_name='scalability_live.csv',mime='text/csv')
        else: st.info('Not executed yet.')

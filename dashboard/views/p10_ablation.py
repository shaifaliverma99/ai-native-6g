import streamlit as st, pandas as pd
from dashboard.backend import experiments as X, simulator as S
from dashboard.components import charts as C
from dashboard.components.controls import network_controls, episodes_seed
from src.sixg import policies as P

TITLE='Ablation Study'

LIVE=[('Baseline (static equal split)',lambda: P.equal_policy,{}),
      ('+ AI resource management (demand-aware)',lambda: P.demand_proportional,{}),
      ('+ AI orchestration (channel-aware discipline)',lambda: P.with_discipline(P.demand_proportional,1),{}),
      ('Full framework (RM + orchestration + overbooking)',lambda: P.with_discipline(P.demand_proportional,1),{'spillover':True}),
      ('Full framework, channel model removed',lambda: P.with_discipline(P.demand_proportional,1),{'channel_aware':False})]

def render(df):
    t1,t2=st.tabs(['Saved ablation (publication table)','Run ablation live'])
    with t1:
        d=X.get('table4_ablation.csv')
        if d is None:
            st.warning('Not available. Run `python experiments/run_all.py --stage ablation`.')
            if st.button('▶ RUN ABLATION STAGE'):
                rc,out,err=X.run_stage('ablation'); st.code(out[-3000:] or err[-2000:]); st.rerun()
        else:
            cols=['configuration','reward','throughput_mbps','latency_ms','energy_eff_mbps_per_w',
                  'utilization','sla_violation_rate','fairness']
            st.dataframe(d[cols].round(4),width='stretch',hide_index=True)
            st.download_button('⬇ Download ablation (CSV)',d.to_csv(index=False),
                               file_name='ablation.csv',mime='text/csv')
            st.plotly_chart(C.ranking(d.configuration,d.reward,'mean reward','{:.4f}'),
                            width='stretch')
            st.plotly_chart(C.panels([
              {'title':'Throughput (Mbps)','x':list(range(len(d))),'y':list(d.throughput_mbps)},
              {'title':'SLA violation rate','x':list(range(len(d))),'y':list(d.sla_violation_rate)},
              {'title':'Fairness (Jain)','x':list(range(len(d))),'y':list(d.fairness)},
            ]),width='stretch')
            st.caption('X positions follow the table order above. Note the fairness/throughput '
                       'trade-off: the channel-aware discipline raises throughput and cuts SLA '
                       'violations but lowers Jain fairness.')
        r=X.get('table_reward_ablation.csv')
        if r is not None:
            st.markdown('**Reward-function ablation**')
            st.dataframe(r.round(4),width='stretch',hide_index=True)
            if len(r)==2:
                v1=r[r.train_reward=='v1_original'].reward.iloc[0]
                v2=r[r.train_reward=='v2_multi'].reward.iloc[0]
                if v1>=v2:
                    st.warning(f'**Honest finding:** the original reward ({v1:.4f}) trains a DQN that '
                               f'scores at least as well as the redesigned multi-objective reward '
                               f'({v2:.4f}) on the same metrics. The reward redesign is **not** an '
                               f'improvement on this problem and is reported as such.')
    with t2:
        cfg=network_controls('abl',inline=True,show_advanced=False)
        ep,sd=episodes_seed('abl',default_ep=4)
        if st.button('▶ RUN LIVE ABLATION',type='primary'):
            rows=[]
            bar=st.progress(0.0)
            for i,(name,pol,extra) in enumerate(LIVE):
                m,_,_=S.evaluate(df,pol(),episodes=ep,seed=sd,**{**cfg,**extra})
                rows.append({'configuration':name,**{k:m[k] for k in
                            ['reward','throughput_mbps','latency_ms','energy_eff_mbps_per_w',
                             'utilization','sla_violation_rate','fairness']}})
                bar.progress((i+1)/len(LIVE))
            st.session_state['abl_live']=pd.DataFrame(rows)
        if 'abl_live' in st.session_state:
            d=st.session_state['abl_live']
            st.dataframe(d.round(4),width='stretch',hide_index=True)
            st.plotly_chart(C.ranking(d.configuration,d.reward,'mean reward','{:.4f}'),width='stretch')
            st.download_button('⬇ Download live ablation (CSV)',d.to_csv(index=False),
                               file_name='ablation_live.csv',mime='text/csv')
        else:
            st.info('Live ablation has not been executed yet.')

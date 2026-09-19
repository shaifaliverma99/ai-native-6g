import streamlit as st, pandas as pd
from dashboard.backend import simulator as S, resource_manager as RM, experiments as X, hardware as HW
from dashboard.components import metrics as M, charts as C
from dashboard.components.controls import network_controls
from src.sixg.slices import SLICES
from src.sixg.env import W_THR,W_QOS,W_FAIR,W_EE,W_LAT,W_WASTE

TITLE='AI Controller'

def render(df):
    cfg=network_controls('ctrl',inline=True)
    seed=st.number_input('Seed',0,9999,0,1,key='ctrl_seed')
    state=S.slot_state(df,seed=seed,**cfg)

    st.subheader('1 — Current network state (what the controller observes)')
    c=st.columns(4)
    M.kpi(c[0],'Total demand',state['total_demand_mbps']/1000,'Gbps','demand_mbps','{:,.2f}')
    M.kpi(c[1],'Cell capacity',state['capacity_mbps']/1000,'Gbps','bandwidth_alloc_mbps','{:,.2f}')
    M.kpi(c[2],'Load vs capacity',100*state['total_demand_mbps']/state['capacity_mbps'],'%',None,'{:,.0f}')
    M.kpi(c[3],'Observability',state['config']['observable'],'',None,'{}')
    st.dataframe(state['per_slice'].round(3),width='stretch',hide_index=True)

    st.subheader('2 — AI decision')
    pol=st.selectbox('Controller',list(RM.catalogue()),
                     index=list(RM.catalogue()).index(RM.PROPOSED_NAME),key='ctrl_pol')
    dec=S.single_decision(df,RM.catalogue()[pol],seed=seed,**cfg)
    c=st.columns(5)
    for i,s in enumerate(SLICES):
        M.kpi(c[i],f'{s} capacity share',100*dec['weights'][i],'%','slice_weights','{:,.0f}')
    from src.sixg import policies as P
    M.kpi(c[3],'Intra-slice discipline',P.DISC_NAMES[dec['discipline']],'','discipline','{}')
    M.kpi(c[4],'Composite reward',dec['reward'],'','reward','{:,.4f}')
    st.caption('Decision = per-slice capacity shares × intra-slice scheduling discipline. '
               'No node/route selection: not modelled.')

    st.subheader('3 — AI objective actually optimised')
    st.dataframe(pd.DataFrame([
        {'term':'Throughput (served/demand)','weight':W_THR,'direction':'maximise'},
        {'term':'QoS (1 - SLA violation rate)','weight':W_QOS,'direction':'maximise'},
        {'term':'Fairness (Jain)','weight':W_FAIR,'direction':'maximise'},
        {'term':'Energy efficiency (normalised)','weight':W_EE,'direction':'maximise'},
        {'term':'Latency (vs slice budget)','weight':-W_LAT,'direction':'minimise'},
        {'term':'Capacity waste','weight':-W_WASTE,'direction':'minimise'},
    ]),width='stretch',hide_index=True)

    st.subheader('4 — Reinforcement learning status')
    curves=X.get('drl_curves.csv')
    drl=X.get('table3_drl.csv')
    if curves is None:
        st.info('No RL training curves found. Run: `python experiments/run_all.py --stage drl`')
    else:
        algo=st.radio('Algorithm',sorted(curves.algorithm.unique()),horizontal=True)
        s=curves[(curves.algorithm==algo)&(curves.observable=='reactive')]
        xcol='episode' if 'episode' in s and s.episode.notna().any() else 'iteration'
        g=s.groupby(xcol).reward
        m=g.mean(); sd=g.std()
        c=st.columns(5)
        M.kpi(c[0],'Episodes/iterations',int(m.index.max()),'','reward','{:,.0f}')
        M.kpi(c[1],'Final reward (mean)',float(m.iloc[-1]),'','reward','{:,.4f}',
              help_text=f'± {float(sd.iloc[-1]):.4f} s.d. across seeds' if len(sd.dropna()) else None)
        M.kpi(c[2],'Best reward',float(m.max()),'','reward','{:,.4f}')
        M.kpi(c[3],'Seeds',int(s.seed.nunique()),'',None,'{:,.0f}')
        if 'epsilon' in s: M.kpi(c[4],'Final epsilon',float(s.epsilon.iloc[-1]),'',None,'{:,.3f}')
        w=max(1,len(m)//20)
        plot=pd.DataFrame({xcol:m.index,'reward (mean over seeds)':m.values,
                           'moving average':m.rolling(w,min_periods=1).mean().values,
                           '+1 s.d.':(m+sd.fillna(0)).values,'-1 s.d.':(m-sd.fillna(0)).values})
        st.plotly_chart(C.series(plot,xcol,['reward (mean over seeds)','moving average',
                                            '+1 s.d.','-1 s.d.'],
                                 'reward','episode' if xcol=='episode' else 'iteration'),
                        width='stretch')
        st.caption('Bands are ±1 s.d. across training seeds; a mean without its spread '
                   'is exactly the reporting gap this project argues against.')
        if drl is not None:
            st.dataframe(drl[['method','observable','reward','reward_std','throughput_mbps',
                              'sla_violation_rate']].round(4),width='stretch',hide_index=True)
        base=X.get('table3_baselines.csv')
        if base is not None and drl is not None:
            bh=base[(base.observable=='reactive')&(~base.method.str.startswith('Oracle'))].reward.max()
            bd=drl[drl.observable=='reactive'].reward.max()
            if bd<bh:
                st.warning(f'**Honest finding:** the best learned policy ({bd:.4f}) scores **below** the '
                           f'best hand-designed heuristic ({bh:.4f}). On this trace deep RL does not '
                           f'beat a demand- and channel-aware heuristic. Reported as measured.')
    g=HW.gpu()
    st.caption(f"Exploration/exploitation is ε-greedy for DQN and a sampled categorical policy for PPO. "
               f"Device available: {'GPU · '+g['name'] if g['available'] else 'CPU only'}.")

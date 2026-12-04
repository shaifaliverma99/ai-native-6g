import streamlit as st, pandas as pd
from dashboard.backend import simulator as S, resource_manager as RM, orchestrator as O, evaluator as E, topology as T, runs as RU
from dashboard.components import metrics as M, charts as C
from dashboard.components.topology_view import render as render_topo
from src.sixg.slices import SLICES

TITLE='Presentation Demo'

# Fixed, reproducible viva configuration.
DEMO=dict(users=20,load_factor=1.5,capacity_ratio=0.6,steps=64,overbook=1.5,
          observable='reactive',channel_aware=True)
SEED=42
STEPS=['Configure network','Generate traffic','Run baseline','Run AI',
       'Optimize resources','Orchestrate network','Compare results','Analyze performance']

def render(df):
    st.caption('A fixed, reproducible 8-step sequence for an M.Tech viva. '
               f'Configuration: {DEMO} · seed {SEED}.')
    c=st.columns([1,1,2])
    if c[0].button('🎓 START PRESENTATION DEMO',type='primary',width='stretch'):
        st.session_state['demo_step']=1
        st.session_state.pop('demo_data',None)
    if c[1].button('↺ Reset',width='stretch'):
        st.session_state.pop('demo_step',None); st.session_state.pop('demo_data',None)
    if 'demo_step' not in st.session_state:
        st.info('Press **START PRESENTATION DEMO**. Each step runs real project code; nothing is pre-recorded.')
        st.markdown('\n'.join(f'{i}. {s}' for i,s in enumerate(STEPS,1)))
        return

    step=st.session_state['demo_step']
    step=st.slider('Demo step',1,len(STEPS),step,1,format='Step %d')
    st.session_state['demo_step']=step
    st.progress(step/len(STEPS))
    st.markdown(f"## STEP {step} — {STEPS[step-1]}")

    if 'demo_data' not in st.session_state:
        with st.spinner('Executing the project pipeline (baseline, AI, oracle)…'):
            mb,tb,conf=S.evaluate(df,RM.baseline(),episodes=6,seed=SEED,**DEMO)
            ma,ta,_=S.evaluate(df,RM.proposed(),episodes=6,seed=SEED,**DEMO)
            mo,to,_=S.evaluate(df,RM.oracle(),episodes=3,seed=SEED,**DEMO)
            state=S.slot_state(df,seed=SEED,**DEMO)
            orc=O.orchestrate(df,seed=SEED,**DEMO)
            topo=T.build(df,RM.proposed(),seed=SEED,max_users=20,**DEMO)
        st.session_state['demo_data']=(mb,ma,mo,tb,ta,conf,state,orc,topo)
        rid,_=RU.save('presentation_demo',{**DEMO,'seed':SEED},ma,seed=SEED,extra=ta)
        st.session_state['demo_rid']=rid
    mb,ma,mo,tb,ta,conf,state,orc,topo=st.session_state['demo_data']

    if step==1:
        st.dataframe(pd.DataFrame([{'parameter':k,'value':v} for k,v in conf.items()]),
                     width='stretch',hide_index=True)
        st.caption('Slice count is fixed at 3 by the data-derived mapping. Capacity, power and '
                   'SLA targets are modelling parameters; demand/latency/signal are real trace rows.')
    elif step==2:
        st.markdown('**Traffic for this slot — real rows from the Zenodo 5G trace**')
        st.dataframe(state['per_slice'].round(3),width='stretch',hide_index=True)
        M.kpi_row([{'label':'Total demand','value':state['total_demand_mbps']/1000,'unit':'Gbps','metric':'demand_mbps','fmt':'{:,.2f}'},
                   {'label':'Cell capacity','value':state['capacity_mbps']/1000,'unit':'Gbps','metric':'bandwidth_alloc_mbps','fmt':'{:,.2f}'},
                   {'label':'Offered load','value':100*state['total_demand_mbps']/state['capacity_mbps'],'unit':'% of C','metric':None,'fmt':'{:,.0f}'}])
        st.plotly_chart(render_topo(topo,h=420),width='stretch')
    elif step==3:
        st.markdown('**Baseline — static equal split across slices**')
        M.kpi_row([{'label':'Throughput','value':mb['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
                   {'label':'Latency','value':mb['latency_ms'],'unit':'ms','metric':'latency_ms','fmt':'{:,.1f}'},
                   {'label':'SLA violations','value':100*mb['sla_violation_rate'],'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
                   {'label':'Utilization','value':100*mb['utilization'],'unit':'%','metric':'utilization','fmt':'{:,.1f}'},
                   {'label':'Reward','value':mb['reward'],'unit':'','metric':'reward','fmt':'{:,.4f}'}])
    elif step==4:
        st.markdown('**Proposed scheduler (rule-based) — demand-aware weights + channel-aware discipline**')
        d=orc['decision']
        cc=st.columns(4)
        for i,s in enumerate(SLICES): M.kpi(cc[i],f'{s} share',100*d['weights'][i],'%','slice_weights','{:,.0f}')
        M.kpi(cc[3],'Discipline',orc['discipline'],'','discipline','{}')
        M.kpi_row([{'label':'Throughput','value':ma['throughput_mbps']/1000,'unit':'Gbps','metric':'throughput_mbps','fmt':'{:,.2f}'},
                   {'label':'Latency','value':ma['latency_ms'],'unit':'ms','metric':'latency_ms','fmt':'{:,.1f}'},
                   {'label':'SLA violations','value':100*ma['sla_violation_rate'],'unit':'%','metric':'sla_violation_rate','fmt':'{:,.1f}'},
                   {'label':'Utilization','value':100*ma['utilization'],'unit':'%','metric':'utilization','fmt':'{:,.1f}'},
                   {'label':'Reward','value':ma['reward'],'unit':'','metric':'reward','fmt':'{:,.4f}'}])
    elif step==5:
        st.markdown('**Resource allocation produced by the scheduler**')
        u=orc['decision']['users']
        st.dataframe(u[['user','slice','demand_mbps','allocated_mbps','served_mbps','satisfaction']].round(2),
                     width='stretch',hide_index=True,height=280)
        st.plotly_chart(C.stacked_allocation(u.head(20)),width='stretch')
    elif step==6:
        st.markdown('**Slice orchestration outcome**')
        st.dataframe(pd.DataFrame(orc['per_slice']).round(3),width='stretch',hide_index=True)
        st.plotly_chart(C.slice_shares(orc['per_slice']),width='stretch')
        for row in orc['per_slice']:
            (st.success if row['status']=='MEETING SLA' else st.error)(
                f"{row['slice']}: {row['status']} — {100*row['satisfaction']:.1f}% of demand served, "
                f"{100*row['sla_violation_rate']:.1f}% of users violating SLA")
    elif step==7:
        st.markdown('**Before vs after vs oracle bound**')
        cmp=E.compare(mb,ma,mo,base_label='Baseline',new_label='AI')
        st.dataframe(cmp.drop(columns=['metric_key']).round(4),width='stretch',hide_index=True)
        st.plotly_chart(C.panels([
          {'title':'Throughput (Gbps)','x':['base','AI','oracle'],
           'y':[mb['throughput_mbps']/1000,ma['throughput_mbps']/1000,mo['throughput_mbps']/1000],
           'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'SLA violations','x':['base','AI','oracle'],
           'y':[mb['sla_violation_rate'],ma['sla_violation_rate'],mo['sla_violation_rate']],'colors':[C.S[0],C.S[2],C.S[1]]},
          {'title':'Fairness (Jain)','x':['base','AI','oracle'],
           'y':[mb['fairness'],ma['fairness'],mo['fairness']],'colors':[C.S[0],C.S[2],C.S[1]]},
        ]),width='stretch')
        st.warning('**Say this out loud in the viva:** throughput and SLA improve a lot, but Jain '
                   'fairness *drops*. That is a genuine multi-objective trade-off, not a defect — '
                   'the channel-aware discipline favours users who convert capacity into throughput.')
    else:
        st.markdown('**Performance analysis and the key scientific point**')
        gap=100*(mo['reward']-ma['reward'])/ma['reward']
        M.kpi_row([{'label':'Reward gain vs baseline','value':E.improvement(mb['reward'],ma['reward'],'reward'),'unit':'%','metric':'reward','fmt':'{:+,.1f}'},
                   {'label':'Gap to oracle','value':gap,'unit':'%','metric':'reward','fmt':'{:+,.2f}'},
                   {'label':'Throughput gain','value':E.improvement(mb['throughput_mbps'],ma['throughput_mbps'],'throughput_mbps'),'unit':'%','metric':'throughput_mbps','fmt':'{:+,.1f}'},
                   {'label':'SLA improvement','value':E.improvement(mb['sla_violation_rate'],ma['sla_violation_rate'],'sla_violation_rate'),'unit':'%','metric':'sla_violation_rate','fmt':'{:+,.1f}'}])
        st.plotly_chart(C.series(ta[ta.episode==0],'step',['reward'],'reward','decision epoch'),width='stretch')
        st.info(f"**Contribution.** The proposed rule-based scheduler improves substantially over the static baseline "
                f"and sits within {gap:.2f}% of the per-step oracle. Because we computed that bound, we "
                f"can also state what would otherwise be hidden: deep RL does **not** beat this "
                f"heuristic on this trace. Quantifying achievable headroom before claiming a learning "
                f"gain is the methodological contribution.")
        st.caption(f"Run saved to results/dashboard_runs/{st.session_state.get('demo_rid','')}")

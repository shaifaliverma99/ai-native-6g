import streamlit as st, pandas as pd
from dashboard.backend import experiments as X, predictor as PR, hardware as HW
from dashboard.components import metrics as M, charts as C

TITLE='AI / RL Training'

def render(df):
    st.caption('Both AI components of this project: a supervised demand forecaster and '
               'reinforcement-learning controllers. Curves are read from saved runs.')
    t1,t2,t3=st.tabs(['Reinforcement learning','Supervised forecaster','Hardware benchmark'])

    with t1:
        curves=X.get('drl_curves.csv')
        if curves is None:
            st.warning('No RL training curves. Run: `python experiments/run_all.py --stage drl`')
            if st.button('▶ RUN DRL STAGE (long: ~20 min)'):
                rc,out,err=X.run_stage('drl')
                st.code(out[-3000:] or err[-2000:]); st.rerun()
        else:
            c=st.columns(2)
            algo=c[0].selectbox('Algorithm',sorted(curves.algorithm.unique()))
            mode=c[1].selectbox('Observability',sorted(curves.observable.unique()))
            s=curves[(curves.algorithm==algo)&(curves.observable==mode)]
            xcol='episode' if 'episode' in s and s.episode.notna().any() else 'iteration'
            g=s.groupby(xcol)
            plot=pd.DataFrame({xcol:g.reward.mean().index,
                               'reward (mean)':g.reward.mean().values,
                               'moving average':g.reward.mean().rolling(max(1,len(g)//20),min_periods=1).mean().values})
            k=st.columns(4)
            M.kpi(k[0],'Training seeds',s.seed.nunique(),'',None,'{:,.0f}')
            M.kpi(k[1],'Final reward',float(g.reward.mean().iloc[-1]),'','reward','{:,.4f}')
            M.kpi(k[2],'Best reward',float(g.reward.mean().max()),'','reward','{:,.4f}')
            M.kpi(k[3],'Episodes',int(g.reward.mean().index.max()),'',None,'{:,.0f}')
            st.plotly_chart(C.series(plot,xcol,['reward (mean)','moving average'],'reward',xcol),
                            width='stretch')
            for extra,lab in [('sla_violation_rate','SLA violation rate vs training'),
                              ('throughput_mbps','Throughput vs training')]:
                if extra in s:
                    p2=pd.DataFrame({xcol:g[extra].mean().index,extra:g[extra].mean().values})
                    st.plotly_chart(C.series(p2,xcol,[extra],lab,xcol),width='stretch')
            st.caption('Loss curves are not persisted by the training loop (only per-episode '
                       'reward and network metrics are recorded) — shown as unavailable rather '
                       'than reconstructed.')
            drl=X.get('table3_drl.csv')
            if drl is not None:
                st.dataframe(drl.round(4),width='stretch',hide_index=True)

    with t2:
        m=PR.metrics()
        if m is None:
            st.warning('No forecaster metrics. Run `python scripts/train_forecaster.py`.')
        else:
            st.markdown('**Forecaster vs naive persistence** (blocked split)')
            st.dataframe(m.round(4),width='stretch',hide_index=True)
            tr=m[m.model=='transformer']; pe=m[m.model=='persistence']
            st.plotly_chart(C.panels([
              {'title':'MAE (Mbps) — lower better','x':list(tr.split)+list(pe.split),
               'y':list(tr.mae_mbps)+list(pe.mae_mbps),
               'colors':[C.S[0]]*len(tr)+[C.S[1]]*len(pe)},
              {'title':'R2 — higher better','x':list(tr.split)+list(pe.split),
               'y':list(tr.r2)+list(pe.r2),'colors':[C.S[0]]*len(tr)+[C.S[1]]*len(pe)},
            ]),width='stretch')
            st.caption('Left bars = transformer, right bars = persistence, per split.')
        b=PR.load(device='cpu')
        if b is None:
            st.info('Forecaster checkpoint not found — train it to enable the prediction scatter.')
        else:
            pr=PR.predict_split(b,'val')
            if pr is not None:
                st.markdown('**Predicted vs actual next-slot demand (validation split)**')
                st.plotly_chart(C.scatter_pred(pr),width='stretch')
        orig=X.get('table7b_original_forecast.csv'); pos=X.get('table7c_positional_ablation.csv')
        if orig is not None:
            with st.expander('Original (invalid) evaluation protocol, for comparison'):
                st.dataframe(orig.round(4),width='stretch',hide_index=True)
                st.caption('Chronological split over one blocky day: R2 negative on both held-out '
                           'splits and beaten by persistence. This is why the split was changed.')
        if pos is not None:
            with st.expander('Positional-encoding ablation'):
                st.dataframe(pos.round(4),width='stretch',hide_index=True)
                st.caption('The missing positional encoding was a real defect, but fixing it is '
                           'performance-neutral here (0.95 lag-1 autocorrelation).')

    with t3:
        gb=X.get('gpu_benchmark.csv'); g=HW.gpu()
        c=st.columns(4)
        M.kpi(c[0],'GPU',g['name'] if g['available'] else 'none',' ',None,'{}')
        M.kpi(c[1],'CUDA',g['cuda'],'',None,'{}')
        M.kpi(c[2],'GPU memory',g['total_mib']/1024,'GiB',None,'{:,.1f}')
        M.kpi(c[3],'Capability',g['capability'],'',None,'{}')
        if gb is None: st.warning('No benchmark. Run `python experiments/run_all.py --stage gpu`.')
        else:
            st.dataframe(gb.round(4),width='stretch',hide_index=True)
            if len(gb)>1 and (gb.set_index('device').loc['cuda','train_seconds'] >=
                              gb.set_index('device').loc['cpu','train_seconds']*0.95):
                st.warning('**Measured finding:** the GPU is **not faster** for this workload. The '
                           'networks are small and the simulator is NumPy on CPU, so the CPU is the '
                           'bottleneck and single-sample GPU inference adds launch overhead. The '
                           'project therefore does not force the workload onto the GPU.')

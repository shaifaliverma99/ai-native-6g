import streamlit as st, pathlib, io, zipfile
from dashboard.backend import experiments as X, runs as RU
from dashboard.components import metrics as M

TITLE='Research Results'
ROOT=pathlib.Path(__file__).resolve().parents[2]

def render(df):
    st.subheader('Research objective')
    st.markdown("""
Given finite cell capacity **C**, *K* concurrent users with **real** measured demands,
latencies and signal levels, and three slices with different latency/rate targets:
choose the per-slice capacity split and intra-slice scheduling discipline that jointly
optimise throughput, QoS, fairness and energy efficiency while limiting latency and waste.
""")
    c=st.columns(2)
    c[0].markdown("""**Methodology**
- Real 5G trace → data-derived slice mapping
- Capacity-constrained single-cell simulator
- Heuristics, exhaustive grid optimum, DQN, PPO
- **Per-step oracle bound** to quantify achievable headroom
""")
    c[1].markdown("""**Dataset / simulation**
- Zenodo DOI 10.5281/zenodo.21625252, 15,760 records
- Real: demand, latency, signal, application type
- Modelled: capacity, SNR→efficiency, latency inflation, power, SLA targets
- Simulator: custom Python/NumPy (no ns-3 / OAI / MATLAB)
""")
    st.subheader('Headline results')
    b=X.get('table3_baselines.csv'); d=X.get('table3_drl.csv')
    if b is not None:
        r=b[b.observable=='reactive']
        orc=r[r.method.str.startswith('Oracle')].reward
        bh=r[~r.method.str.startswith('Oracle')].reward.max()
        bl=r[r.method=='RoundRobin'].reward
        k=st.columns(4)
        if len(bl): M.kpi(k[0],'Static baseline',float(bl.iloc[0]),'reward','reward','{:,.4f}')
        M.kpi(k[1],'Best heuristic',float(bh),'reward','reward','{:,.4f}')
        if d is not None and len(d):
            M.kpi(k[2],'Best learned (DQN/PPO)',float(d[d.observable=='reactive'].reward.max()),'reward','reward','{:,.4f}')
        if len(orc): M.kpi(k[3],'Oracle bound',float(orc.iloc[0]),'reward','reward','{:,.4f}')
        if len(orc):
            st.info(f'Best deployable heuristic is within **{100*(float(orc.iloc[0])-bh)/bh:.2f}%** of the '
                    f'per-step oracle. Deep RL does **not** exceed it on this trace — reported as measured.')
    st.subheader('All result tables')
    for name,label in X.TABLES.items():
        t=X.get(name)
        with st.expander(f'{label} · results/{name}',expanded=False):
            if t is None: st.warning('Not available — run the experiment stage that produces it.')
            else:
                st.dataframe(t.round(4),width='stretch',hide_index=True)
                st.download_button(f'⬇ {name}',t.to_csv(index=False),file_name=name,
                                   mime='text/csv',key=f'dl_{name}')
                st.download_button(f'⬇ {name.replace(".csv",".json")}',
                                   t.to_json(orient='records',indent=2),
                                   file_name=name.replace('.csv','.json'),mime='application/json',
                                   key=f'dlj_{name}')
    st.subheader('Figures')
    figs=X.figures()
    if not figs: st.warning('No figures — run `python experiments/make_figures.py`.')
    for p in figs:
        st.image(str(p),caption=p.name,width='stretch')
        st.download_button(f'⬇ {p.name}',p.read_bytes(),file_name=p.name,mime='image/png',key=f'f_{p.name}')

    st.subheader('Download everything')
    if st.button('📦 Build results bundle (ZIP)'):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for name in X.TABLES:
                p=ROOT/'results'/name
                if p.exists(): z.write(p,f'results/{name}')
            for p in figs: z.write(p,f'figures/{p.name}')
            for extra in ['results/RESULTS.md','README.md','PROJECT_WORKFLOW.md',
                          'BASELINE_RESULTS.json','BASELINE_RESULTS.csv','configs/config.yaml',
                          'configs/full_6g.yaml']:
                q=ROOT/extra
                if q.exists(): z.write(q,extra)
        st.download_button('⬇ Download bundle',buf.getvalue(),file_name='ai_native_6g_results.zip',
                           mime='application/zip')
    st.subheader('Dashboard experiment runs (reproducibility)')
    l=RU.listing()
    if l.empty: st.caption('No dashboard runs saved yet. Each run writes experiment_config.json, results.json and results.csv.')
    else: st.dataframe(l,width='stretch',hide_index=True)

    st.subheader('Limitations')
    st.markdown("""
1. **Single-day, single-cell trace** (15,760 rows). Demand autocorrelation is 0.95 at lag 1
   and 0.89 at lag 120, so no split decorrelates neighbouring blocks: the forecasting result
   measures **one-step-ahead nowcasting**, not extrapolation into an unseen regime.
2. **Application-type legend is unpublished** — slices are derived from per-type statistics.
3. **No physical layer**: no mobility, queueing, HARQ, coding or interference. Capacity,
   power and SLA targets are defined parameters, not measurements.
4. **The oracle bounds only this action space** (28 weight vectors × 4 disciplines).
5. **Deep RL shows no benefit here** — a property of this trace and formulation.
6. **RIS / ISAC / semantic modules are proxies** with no validated physical model.
""")
    st.subheader('Future work')
    st.markdown("""
- Multi-day / multi-cell traces so cross-regime forecasting can be evaluated honestly
- Per-user continuous allocation with a convex-optimisation oracle
- End-to-end coupling of the forecaster into the proactive controller
- Validate RIS/ISAC abstractions against ns-3/5G-LENA or O-RAN traces
- Multi-agent orchestration across cells
""")

import streamlit as st, pathlib
TITLE='System Architecture'
ROOT=pathlib.Path(__file__).resolve().parents[2]

def render(df):
    st.caption('Diagram matches the implementation: each box names the module that provides it.')
    st.code("""                        USER APPLICATIONS
              eMBB / URLLC / mMTC traffic (Zenodo 5G trace)
                               |
                               v
                       6G NETWORK SERVICES
                  per-slice latency & min-rate targets
                        src/sixg/slices.py
                               |
                               v
                        NETWORK SLICING
              3 data-derived slices (Application_Type stats)
                               |
                               v
                   AI-NATIVE CONTROL LAYER
        +----------------------+----------------------+
        |                      |                      |
        v                      v                      v
   Prediction AI        Resource Management     Orchestration AI
  src/models.py         src/sixg/policies.py    src/sixg/env.py
 TemporalTransformer    demand+channel aware    weights x discipline
        |                      |                      |
        +----------------------+----------------------+
                               v
                          6G NETWORK  (simulated)
                          src/sixg/env.py
            capacity constraint | SNR->efficiency | latency & power
                               |
                 +-------------+-------------+
                 v             v             v
               "Edge"        Core         (no cloud tier)
           logical per-slice  scheduler     NOT MODELLED
                 |             |
                 +-------------+
                               v
                          MONITORING
        throughput / latency / SLA / energy / fairness / utilization
                               |
                               v
                         AI FEEDBACK
             utilisation, fairness, per-slice unmet demand
                               |
                               +---------> AI CONTROLLER (next epoch)""",language='text')
    st.warning('Deviation from the generic reference architecture, stated explicitly: there is '
               '**no cloud tier, no VNF placement and no routing layer** in this implementation. '
               '"Edge" is a logical per-slice grouping, not a physical node with its own capacity.')
    st.subheader('Deployment architecture')
    st.code("""USER BROWSER
   |
   v
STREAMLIT  dashboard/app.py          (thin: navigation + rendering only)
   |
   v
dashboard/backend/                   (no network logic of its own)
   simulator.py      -> src/sixg/env.py         real simulator
   resource_manager.py -> src/sixg/policies.py  real policies
   orchestrator.py   -> slice decisions + SLA matching
   predictor.py      -> models/forecaster.pt    trained forecaster
   evaluator.py      -> metric comparison / improvement arithmetic
   topology.py       -> logical graph from the actual slot
   experiments.py    -> results/*.csv, can launch experiments/run_all.py
   runs.py           -> experiment_config.json + results.json + results.csv
   capabilities.py   -> provenance registry (REAL / SIM / EXPERIMENT / HOST / UNAVAILABLE)
   |
   v
results/ , figures/ , models/""",language='text')
    st.subheader('Generated diagrams')
    d=ROOT/'presentation_assets'
    imgs=sorted(d.glob('*.png')) if d.exists() else []
    if not imgs: st.warning('Run `python experiments/make_diagrams.py` to generate them.')
    for p in imgs: st.image(str(p),caption=p.name,width='stretch')

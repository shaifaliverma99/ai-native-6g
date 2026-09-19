"""AI-NATIVE 6G NETWORK CONTROL CENTER — Streamlit entry point.

IMPORTANT: the page modules live in dashboard/views/, NOT dashboard/pages/.
Streamlit reserves a folder named `pages/` next to the entrypoint and turns every .py
inside it into an auto-discovered navigation page. These modules only define TITLE and
render(df), so Streamlit executed them standalone and rendered EMPTY screens alongside
this app's own sidebar navigation. Renaming the folder removes the collision. Do not
rename it back.

Thin by design: navigation, dataset caching and error containment only. All network
logic lives in dashboard/backend/, which calls the project's real modules
(src/sixg/env.py, src/sixg/policies.py, src/models.py).

Run:  streamlit run dashboard/app.py
"""
import sys, pathlib, traceback
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))

import streamlit as st

st.set_page_config(page_title='AI-Native 6G Network Control Center',page_icon='📡',
                   layout='wide',initial_sidebar_state='expanded')

from dashboard.views import (p01_executive,p02_simulation,p03_resources,p04_orchestration,
                             p05_topology,p06_ai_controller,p07_feedback,p08_performance,
                             p09_training,p10_ablation,p11_robustness,p12_research,
                             p13_architecture,p14_demo,p15_about)
from dashboard.backend import hardware as HW

PAGES=[('1 · Executive Dashboard',p01_executive),
       ('2 · Live 6G Simulation',p02_simulation),
       ('3 · Resource Management',p03_resources),
       ('4 · Network Orchestration',p04_orchestration),
       ('5 · Network Topology',p05_topology),
       ('6 · AI Controller',p06_ai_controller),
       ('7 · AI Feedback Loop',p07_feedback),
       ('8 · Performance Analysis',p08_performance),
       ('9 · AI / RL Training',p09_training),
       ('10 · Ablation Study',p10_ablation),
       ('11 · Robustness & Scalability',p11_robustness),
       ('12 · Research Results',p12_research),
       ('13 · System Architecture',p13_architecture),
       ('14 · Presentation Demo',p14_demo),
       ('15 · About the Research',p15_about)]

@st.cache_resource(show_spinner='Loading the Zenodo 5G trace…')
def dataset():
    """Cached once per process: never reloaded, never retrained on startup."""
    from dashboard.backend.simulator import dataset as _d
    return _d()

def main():
    st.title('📡 AI-Native 6G Network Control Center')
    st.caption('Intelligent Resource Management • Network Orchestration • AI-Driven Closed-Loop Optimization')

    names=[n for n,_ in PAGES]
    choice=st.sidebar.radio('Navigation',names,key='nav')
    st.sidebar.divider()
    g=HW.gpu(); h=HW.host()
    st.sidebar.markdown('**Compute**')
    st.sidebar.caption(f"Device: {'GPU' if g['available'] else 'CPU'}\n\n"
                       f"{g['name'] if g['available'] else h['platform'][:40]}\n\n"
                       f"CUDA {g['cuda']} · torch {h['torch']}"
                       + (f"\n\nGPU memory {g['total_mib']/1024:.1f} GiB · cap {g['capability']}" if g['available'] else ''))
    st.sidebar.divider()
    st.sidebar.caption('Demands, latencies and signal levels are **real rows** from the Zenodo 5G '
                       'slicing trace (15,760 records). Capacity, power, latency inflation and SLA '
                       'targets are **modelling parameters defined in this work**. Every figure is '
                       'labelled with its provenance; quantities this project does not model are '
                       'shown as UNAVAILABLE, never invented.')

    try:
        df=dataset()
    except Exception as e:
        st.error('**Dataset unavailable.** The dashboard cannot run without the 5G trace.')
        st.code(str(e))
        st.info('Fix: `python scripts/download_datasets.py --dataset zenodo`')
        return

    page=dict(PAGES)[choice]
    st.header(getattr(page,'TITLE',choice))
    try:
        page.render(df)
    except Exception:
        st.error('This page failed to render. The rest of the dashboard is unaffected.')
        st.exception_shown=True
        with st.expander('Traceback (for debugging)'):
            st.code(traceback.format_exc())
        st.info('If this page depends on an experiment that has not been run yet, run '
                '`python experiments/run_all.py --stage all` and reload.')

if __name__=='__main__':
    main()

"""Deployment tests for the AI-Native 6G Control Center.

Streamlit renders page code over the websocket, so an HTTP 200 on / proves nothing.
AppTest executes the real script (including the real simulator calls) and surfaces any
exception, so these tests fail if a page is broken.
"""
import sys, pathlib, pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest

APP=str(ROOT/'dashboard'/'app.py')
LEGACY=str(ROOT/'deployment'/'app.py')
PAGES=['1 · Executive Dashboard','2 · Live 6G Simulation','3 · Resource Management',
       '4 · Network Orchestration','5 · Network Topology','6 · AI Controller',
       '7 · AI Feedback Loop','8 · Performance Analysis','9 · AI / RL Training',
       '10 · Ablation Study','11 · Robustness & Scalability','12 · Research Results',
       '13 · System Architecture','14 · Presentation Demo','15 · About the Research']

def run(page=None,timeout=900,app=APP):
    at=AppTest.from_file(app,default_timeout=timeout); at.run()
    assert not at.exception, f'app load failed: {[e.message for e in at.exception]}'
    if page:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f'page {page!r} raised: {[e.message for e in at.exception]}'
    return at

def test_no_reserved_pages_directory():
    """Streamlit turns every .py in a sibling folder named `pages/` into an
    auto-discovered navigation page. Our page modules only define TITLE and render(df),
    so Streamlit executed them standalone and showed EMPTY screens next to the app's own
    navigation. The folder must stay named `views/`."""
    entry=pathlib.Path(APP).parent
    assert not (entry/'pages').exists(), \
        "dashboard/pages/ is reserved by Streamlit's multipage router -- use views/"
    assert (entry/'views').exists()

def test_page_modules_are_modules_not_scripts():
    """Each view must expose TITLE + render(df) and must NOT render at import time."""
    import importlib
    for name in ['p01_executive','p08_performance','p15_about']:
        m=importlib.import_module(f'dashboard.views.{name}')
        assert hasattr(m,'TITLE') and callable(getattr(m,'render',None)), name

def test_app_starts():
    at=run()
    assert any('AI-Native 6G' in t.value for t in at.title)

def test_sidebar_lists_all_fifteen_pages():
    at=run()
    assert len(at.sidebar.radio[0].options)==15

@pytest.mark.parametrize('page',PAGES)
def test_every_page_renders_real_content(page):
    """Not just a header: a page that renders only a title is the failure mode the
    reserved-`pages/` bug produced (blank screens)."""
    at=run(page)
    assert len(at.header)>0, f'{page} rendered no header'
    widgets=(len(at.dataframe)+len(at.metric)+len(at.markdown)+len(at.button)
             +len(at.slider)+len(at.selectbox)+len(at.info)+len(at.warning)
             +len(at.caption)+len(at.code)+len(at.subheader))
    assert widgets>=3, f'{page} rendered almost nothing ({widgets} elements)'

def test_legacy_entry_point_still_works():
    at=run(app=LEGACY)
    assert any('AI-Native 6G' in t.value for t in at.title)

def test_simulation_runs_ai_optimization():
    at=run('2 · Live 6G Simulation')
    btn=[b for b in at.button if 'AI OPTIMIZATION' in b.label]
    assert btn, 'RUN AI OPTIMIZATION button missing'
    btn[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.dataframe)>0 or len(at.metric)>0

def test_simulation_shows_placeholder_before_running():
    at=run('2 · Live 6G Simulation')
    assert any('not been executed' in i.value.lower() for i in at.info), \
        'page should say the experiment has not been run yet'

def test_orchestration_admission_decision():
    at=run('4 · Network Orchestration')
    btn=[b for b in at.button if 'ORCHESTRATION' in b.label]
    assert btn
    btn[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.dataframe)>0

def test_performance_comparison_runs():
    at=run('8 · Performance Analysis')
    btn=[b for b in at.button if 'RUN COMPARISON' in b.label]
    assert btn
    btn[0].click().run()
    assert not at.exception, [e.message for e in at.exception]

def test_presentation_demo_all_steps():
    at=run('14 · Presentation Demo')
    btn=[b for b in at.button if 'PRESENTATION DEMO' in b.label]
    assert btn
    btn[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    for step in range(1,9):
        at.slider[0].set_value(step).run()
        assert not at.exception, f'demo step {step} raised: {[e.message for e in at.exception]}'

def test_unavailable_metrics_are_labelled_not_invented():
    """Requested-but-unmodelled quantities must render as UNAVAILABLE."""
    at=run('1 · Executive Dashboard')
    body=' '.join([m.value for m in at.markdown])
    assert 'UNAVAILABLE' in body, 'packet loss / CPU allocation should be marked UNAVAILABLE'

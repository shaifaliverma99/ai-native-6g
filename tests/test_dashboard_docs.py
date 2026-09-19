"""The deployment artefacts must exist and stay consistent with the code."""
import pathlib, json, re
import pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1]

def test_deployment_files_exist():
    for f in ['requirements-dashboard.txt','run_dashboard.sh','README_DASHBOARD.md',
              'PROJECT_WORKFLOW.md','BASELINE_RESULTS.json','BASELINE_RESULTS.csv',
              'dashboard/app.py']:
        assert (ROOT/f).exists(), f

def test_run_dashboard_is_executable():
    assert (ROOT/'run_dashboard.sh').stat().st_mode & 0o111

def test_baseline_results_record_unavailable_metrics():
    d=json.loads((ROOT/'BASELINE_RESULTS.json').read_text())
    assert d['metrics_not_implemented_in_original_project'], 'must record what is missing'
    for k,v in d['metrics_not_implemented_in_original_project'].items():
        assert len(v)>20, f'{k} needs a reason'
    assert d['dataset']['records']==15760
    c=pd.read_csv(ROOT/'BASELINE_RESULTS.csv')
    assert (c.provenance.str.startswith('UNAVAILABLE')).any()

def test_readme_documents_every_page():
    t=(ROOT/'README_DASHBOARD.md').read_text()
    for n in range(1,16): assert re.search(rf'\|\s*{n}\s',t), f'page {n} not in the page map'

def test_all_fifteen_pages_are_registered():
    t=(ROOT/'dashboard'/'app.py').read_text()
    assert t.count('p0')+t.count('p1')>=15
    import sys; sys.path.insert(0,str(ROOT))
    from dashboard.app import PAGES
    assert len(PAGES)==15
    for _,mod in PAGES:
        assert hasattr(mod,'render') and hasattr(mod,'TITLE')

def test_workflow_doc_states_what_is_not_implemented():
    t=(ROOT/'PROJECT_WORKFLOW.md').read_text()
    for phrase in ['NOT IMPLEMENTED','not used','NOT AVAILABLE']:
        assert phrase in t

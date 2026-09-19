"""Every runnable entry point must actually execute, from any working directory.

Added after `scripts/run_full_6g_framework.py` broke: it inserted only ROOT/src on
sys.path, so a later `from src.config import ...` raised ModuleNotFoundError. Nothing in
the suite executed that script, so 108 tests passed while it was broken.
"""
import subprocess, sys, pathlib, pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]

FAST=['scripts/audit_dataset.py','scripts/prepare_data.py','scripts/evaluate.py',
      'scripts/run_full_6g_framework.py','experiments/make_figures.py',
      'experiments/make_diagrams.py',
      'paper/make_tables.py','paper/make_paper_figures.py']
# make_report.py is exercised by its own guarded tests below, not here: running it
# unguarded from inside pytest re-enters the suite.

@pytest.mark.parametrize('script',FAST)
def test_script_runs_from_project_root(script):
    r=subprocess.run([sys.executable,str(ROOT/script)],cwd=str(ROOT),
                     capture_output=True,text=True,timeout=1800)
    assert r.returncode==0, f'{script} failed:\n{r.stderr[-800:]}'

@pytest.mark.parametrize('script',['scripts/audit_dataset.py','scripts/prepare_data.py',
                                   'scripts/run_full_6g_framework.py'])
def test_script_runs_from_a_foreign_cwd(script,tmp_path):
    """Scripts anchor themselves to the project root, so cwd must not matter."""
    r=subprocess.run([sys.executable,str(ROOT/script)],cwd=str(tmp_path),
                     capture_output=True,text=True,timeout=1800)
    assert r.returncode==0, f'{script} failed from {tmp_path}:\n{r.stderr[-800:]}'

def test_every_script_has_a_main_guard_or_runs_top_level():
    """A script that only defines functions would silently do nothing."""
    for s in FAST:
        t=(ROOT/s).read_text()
        assert ('__main__' in t) or ('def main' not in t), f'{s}: main() defined but never called'

def test_help_flags_work_where_argparse_is_used():
    for s in ['scripts/prepare_data.py','scripts/train_forecaster.py','scripts/train_dqn.py',
              'experiments/run_all.py','experiments/run_continuous.py',
              'experiments/make_screenshots.py']:
        if 'argparse' not in (ROOT/s).read_text(): continue
        r=subprocess.run([sys.executable,str(ROOT/s),'--help'],cwd=str(ROOT),
                         capture_output=True,text=True,timeout=600)
        assert r.returncode==0, f'{s} --help failed:\n{r.stderr[-400:]}'


def test_make_report_does_not_recurse_under_pytest():
    """make_report.py runs the whole pytest suite to build Table 6, and the suite runs
    make_report.py -- without a guard that recurses without bound (observed: three
    nested runs spinning for 13 minutes before being killed). Under pytest it must skip
    the inner run and say so."""
    import os, time
    t0=time.time()
    r=subprocess.run([sys.executable,str(ROOT/'experiments'/'make_report.py')],
                     cwd=str(ROOT),capture_output=True,text=True,timeout=600,
                     env={**os.environ,'PYTEST_CURRENT_TEST':'guard::test'})
    assert r.returncode==0, r.stderr[-600:]
    assert time.time()-t0 < 300, 'make_report took too long: the guard may not be firing'
    txt=(ROOT/'results'/'RESULTS.md').read_text()
    assert 'Test run skipped' in txt, 'recursion guard did not fire'

def test_make_report_writes_a_test_count_when_run_directly(tmp_path):
    """Sanity: the guard must not permanently disable Table 6."""
    src=(ROOT/'experiments'/'make_report.py').read_text()
    assert "SIXG_SKIP_SELFTEST" in src and "PYTEST_CURRENT_TEST" in src
    assert "pytest','tests','-q'" in src.replace('"',"'"), 'the direct path must still run the suite'

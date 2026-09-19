"""Shared test setup."""
import os, tempfile

# Dashboard tests click RUN buttons, which persist an experiment run. Without this the
# suite writes a new folder into results/dashboard_runs on every execution (85 had
# accumulated). Redirect them to a throwaway directory for the whole session.
os.environ.setdefault('SIXG_RUNS_DIR', tempfile.mkdtemp(prefix='sixg-test-runs-'))

"""Access to results produced by experiments/run_all.py, plus on-demand stage runs."""
import pathlib, subprocess, sys
import pandas as pd

ROOT=pathlib.Path(__file__).resolve().parents[2]
R=ROOT/'results'; F=ROOT/'figures'

TABLES={'table3_baselines.csv':'Baseline comparison (heuristics, grid optimum, oracle)',
        'table3_drl.csv':'Deep RL agents (DQN, PPO)',
        'table_reward_ablation.csv':'Reward-function comparison',
        'table4_ablation.csv':'Component ablation',
        'table5_generalization.csv':'Generalization across conditions',
        'table_scalability.csv':'Scalability / stress test',
        'gpu_benchmark.csv':'CPU vs GPU benchmark',
        'forecast_metrics.csv':'Demand forecaster vs persistence',
        'table7b_original_forecast.csv':'Forecaster under the ORIGINAL split',
        'table7c_positional_ablation.csv':'Positional-encoding ablation',
        'table1b_episode_start_fix.csv':'Effect of the episode-start bugfix',
        'baseline_comparison.csv':'Original project baseline (Table 1)',
        'drl_curves.csv':'DRL training curves',
        'experiment_summary.csv':'Experiment registry (provenance)'}

def has(name): return (R/name).exists()
def get(name):
    p=R/name
    return pd.read_csv(p) if p.exists() else None
def figures(): return sorted(F.glob('*.png')) if F.exists() else []
def missing(): return [n for n in TABLES if not has(n)]

def run_stage(stage,timeout=5400):
    """Run one experiment stage as a subprocess (the dashboard never trains inline)."""
    cmd=[sys.executable,str(ROOT/'experiments'/'run_all.py'),'--stage',stage]
    p=subprocess.run(cmd,cwd=str(ROOT/'experiments'),capture_output=True,text=True,timeout=timeout)
    return p.returncode,(p.stdout or '')[-6000:],(p.stderr or '')[-3000:]

def rebuild_figures(timeout=1800):
    p=subprocess.run([sys.executable,str(ROOT/'experiments'/'make_figures.py')],
                     capture_output=True,text=True,timeout=timeout)
    return p.returncode,(p.stdout or '')[-4000:]

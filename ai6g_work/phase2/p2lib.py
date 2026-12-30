"""Phase 2 shared setup. Reads the frozen Phase 1 source (ai-native-6g-main/src) and data
read-only; every output is written under phase2/. Run with `python -I`."""
import sys, os, pathlib, copy
P2 = pathlib.Path(__file__).resolve().parent
ROOT = P2.parent / 'ai-native-6g-main'
sys.path.insert(0, str(ROOT))
os.chdir(P2)                       # never write into the Phase 1 tree
import numpy as np, pandas as pd
import src.data as _data
_data.ROOT = ROOT                  # data/raw is resolved against the Phase 1 tree
from src.data import load_primary
import src.sixg.env as E
import src.sixg.policies as P
import src.sixg.slices as SL
from src.sixg.mux import MuxSliceEnv
from src.sixg.env import rollout
from src.sixg.policies_mux import full_heuristic_suite, floor_suite

DF = load_primary()
KAPPAS = {'real': (None, 0.0), 'k1': (1.0, 0.0), 'kinf': (np.inf, 0.0)}   # (kappa, phi)
ORIG = ['DemandProportional', 'ChannelAwareGreedy', 'DemandProp+MaxCI',
        'DemandProp+Coverage', 'DemandProp+SmallestFirst']                 # as in Phase 1
# Phase 2 seeds are disjoint from every Phase 1 seed (0-4, 42-57, 100-102, 200-204, 900-902)
TUNE_SEEDS = [400, 401, 402]; TUNE_EPISODES = 6
EVAL_SEEDS = list(range(300, 310)); EVAL_EPISODES = 10

BASE_SLA = copy.deepcopy(SL.SLA)
# One-at-a-time perturbations around the base configuration.
# env: constructor kwargs; const: module constants in sixg.env; lat/rate: SLA multipliers.
PERTURB = {'base': {}}
for v in (0.3, 0.45, 0.8, 1.0): PERTURB[f'capacity={v}'] = {'env': {'capacity_ratio': v}}
for v in (1.0, 1.25, 2.0, 3.0): PERTURB[f'overbook={v}'] = {'env': {'overbook': v}}
PERTURB['spillover=off'] = {'env': {'spillover': False}}
for v in (15.0, 45.0):          PERTURB[f'snr_clip={v}'] = {'const': {'SNR_CLIP_DB': v}}
for v in (1.0, 4.0):            PERTURB[f'alpha={v}'] = {'const': {'ALPHA': v}}
for v in (0.5, 2.0):            PERTURB[f'sla_latency_x{v}'] = {'lat': v}
for v in (0.8, 1.2):            PERTURB[f'sla_rate_x{v}'] = {'rate': v}

# Joint changes (capacity x borrowing ceiling), added for the combined-assumption grid.
for _c in (0.3, 0.6, 1.0):
    for _o in (1.0, 1.5, 3.0):
        if (_c, _o) != (0.6, 1.5):
            PERTURB[f'joint:capacity={_c},overbook={_o}'] = {'env': {'capacity_ratio': _c, 'overbook': _o}}

# Reward-weight changes (same four alternatives as used elsewhere in this project).
PERTURB['weights=sla_heavy'] = {'const': {'W_QOS': 0.50}}
PERTURB['weights=throughput_heavy'] = {'const': {'W_THR': 0.70}}
PERTURB['weights=fairness_heavy'] = {'const': {'W_FAIR': 0.30}}
PERTURB['weights=no_energy_latency'] = {'const': {'W_EE': 0.0, 'W_LAT': 0.0}}

def apply_perturb(name):
    spec = PERTURB[name]
    for k, v in spec.get('const', {}).items():
        setattr(E, k, v)
        if hasattr(P, k): setattr(P, k, v)        # policies.py binds ALPHA at import
    for n, s in BASE_SLA.items():
        SL.SLA[n]['latency_ms'] = s['latency_ms'] * spec.get('lat', 1.0)
        SL.SLA[n]['min_rate_frac'] = min(1.0, s['min_rate_frac'] * spec.get('rate', 1.0))
    return spec.get('env', {})

def make_env_fn(mix, name):
    kw = apply_perturb(name); kappa, phi = KAPPAS[mix]
    return lambda: MuxSliceEnv(DF, kappa=kappa, phi=phi, load_factor=1.0, disciplines=4,
                               observable='reactive', **kw)

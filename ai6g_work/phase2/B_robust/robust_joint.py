"""E1: does the starvation finding survive changes to the simulator's assumed parameters?
Usage: robust.py <mix> <perturbation>. Rule selection on TUNE seeds, reporting on EVAL seeds
(both disjoint from Phase 1). Writes out/<mix>__<perturbation>.csv (per-episode rewards)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from p2lib import *
mix, pert = sys.argv[1], sys.argv[2]
fn = make_env_fn(mix, pert)

def table(policy, seeds, eps):
    rows = []
    for s in seeds:
        r, _ = rollout(fn(), policy, episodes=eps, seed=s)
        rows += [{'seed': s, 'episode': i, 'reward': x['reward'], 'sla': x['sla_violation_rate'],
                  'fair': x['fairness'], 'thr': x['throughput_mbps']} for i, x in enumerate(r)]
    return pd.DataFrame(rows)

suite = {k: v for k, v in full_heuristic_suite().items() if k not in ('Random', 'RoundRobin')}
tune = {n: table(p, TUNE_SEEDS, TUNE_EPISODES).reward.mean() for n, p in suite.items()}
best_o = max(ORIG, key=tune.get); best_f = max(floor_suite(), key=tune.get)
roles = {'original': (best_o, suite[best_o]), 'repaired': (best_f, suite[best_f]),
         'oracle': ('Oracle', P.oracle_policy)}
out = []
for role, (nm, pol) in roles.items():
    t = table(pol, EVAL_SEEDS, EVAL_EPISODES); t['role'] = role; t['policy'] = nm; out.append(t)
d = pd.concat(out); d['mix'] = mix; d['perturbation'] = pert
d.to_csv(pathlib.Path(__file__).parent / 'out_joint' / f'{mix}__{pert}.csv', index=False)
print(mix, pert, best_o, best_f, d.groupby('role').reward.mean().round(4).to_dict(), flush=True)

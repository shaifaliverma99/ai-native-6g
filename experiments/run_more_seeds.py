"""Extra training seeds for DQN/PPO (reactive) + significance tests against the best heuristic.

Writes results/table_seeds_per_seed.csv and results/table_seeds_stats.csv ONLY; it does not
touch models/ or any committed table. Seeds 42-44 are re-used from the main programme
(deterministic given the seed), 45.. are new.
  python experiments/run_more_seeds.py --algo DQN --seeds 45 46 47   (one process per group)
  python experiments/run_more_seeds.py --stats
"""
import argparse, sys, pathlib, pandas as pd, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, load_primary, SixGSliceEnv, P, train_dqn, train_ppo, eval_policy
R = ROOT/'results'
ap = argparse.ArgumentParser(); ap.add_argument('--algo'); ap.add_argument('--seeds', type=int, nargs='*')
ap.add_argument('--stats', action='store_true'); a = ap.parse_args()
if a.stats:
    from scipy import stats
    d = pd.concat([pd.read_csv(f) for f in sorted(R.glob('seeds_part_*.csv'))]); d.to_csv(R/'table_seeds_per_seed.csv', index=False)
    b = pd.read_csv(R/'table3_baselines.csv'); b = b[b.observable == 'reactive'].set_index('method')
    best = b.drop('Oracle(upper bound)').reward.max(); orc = b.loc['Oracle(upper bound)', 'reward']
    rows = []; rng = np.random.default_rng(0)
    for algo, g in d.groupby('algorithm'):
        x = g.reward.values; diff = x - best
        w = stats.wilcoxon(diff, alternative='less') if len(x) > 5 else None
        bs = [rng.choice(x, len(x)).mean() for _ in range(10000)]
        rows.append(dict(algorithm=algo, n_seeds=len(x), mean=x.mean(), std=x.std(ddof=1), min=x.min(), max=x.max(),
                         ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5),
                         best_heuristic=best, oracle=orc, seeds_above_heuristic=int((x > best).sum()),
                         wilcoxon_p_below_heuristic=(w.pvalue if w else np.nan),
                         gap_to_oracle_pct=100*(orc-x.mean())/orc))
    pd.DataFrame(rows).to_csv(R/'table_seeds_stats.csv', index=False); print(pd.DataFrame(rows).T); sys.exit()
DF = load_primary(); fn = lambda: SixGSliceEnv(DF, disciplines=4, observable='reactive'); out = []
for sd in a.seeds:
    if a.algo == 'DQN': ag, _, dt = train_dqn(fn(), episodes=800, eps1=0.02, device='cpu', seed=sd); pol = ag.policy()
    else: ag, _, dt = train_ppo(fn(), iterations=300, horizon=512, device='cpu', seed=sd); pol = ag.policy()
    m, _ = eval_policy(fn, pol); out.append(dict(algorithm=a.algo, seed=sd, reward=m['reward'], throughput_mbps=m['throughput_mbps'], sla_violation_rate=m['sla_violation_rate'], train_s=dt))
    print(a.algo, sd, round(m['reward'], 4), f'{dt:.0f}s', flush=True)
pd.DataFrame(out).to_csv(R/f'seeds_part_{a.algo}_{a.seeds[0]}.csv', index=False)

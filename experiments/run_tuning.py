"""Fair hyperparameter sweep for DQN and PPO (reactive setting).

Protocol (no leakage into the reported comparison):
  * tune   : each config trained on TUNE_SEEDS (100,101) and scored on TUNE_EVAL seeds (10-14),
             which are disjoint from the final training seeds (42-53) and the final evaluation seeds (0-4).
  * aggregate : pick the config with the best mean tuning reward (ties -> first).
  * final  : retrain the selected config on seeds 42-53 and score on EVAL_SEEDS (0-4), exactly like the
             default-config runs in results/table_seeds_per_seed.csv, so the two are directly comparable.
  * stats  : tuned vs default (paired by seed) and tuned vs best heuristic.
Usage:  --stage tune --algo DQN --idx 0 | --stage aggregate | --stage final --algo DQN --seeds 42 43 44 | --stage stats
"""
import argparse, itertools, json, sys, pathlib, pandas as pd, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, load_primary, SixGSliceEnv, train_dqn, train_ppo, eval_policy
R = ROOT/'results'
TUNE_SEEDS = [100, 101]; TUNE_EVAL = [10, 11, 12, 13, 14]
GRID = {'DQN': [dict(lr=a, gamma=b, target_every=c) for a, b, c in itertools.product([3e-4, 1e-3, 3e-3], [0.9, 0.95, 0.99], [200, 1000])],
        'PPO': [dict(lr=a, ent=b) for a, b in itertools.product([1e-4, 3e-4, 1e-3], [0.003, 0.01, 0.03])]}
DEFAULT = {'DQN': dict(lr=1e-3, gamma=0.95, target_every=200), 'PPO': dict(lr=3e-4, ent=0.01)}
ap = argparse.ArgumentParser(); ap.add_argument('--stage'); ap.add_argument('--algo'); ap.add_argument('--idx', type=int)
ap.add_argument('--seeds', type=int, nargs='*'); a = ap.parse_args()

def train(algo, cfg, seed, fn):
    if algo == 'DQN': ag, _, dt = train_dqn(fn(), episodes=800, eps1=0.02, device='cpu', seed=seed, **cfg); return ag.policy(), dt
    ag, _, dt = train_ppo(fn(), iterations=300, horizon=512, device='cpu', seed=seed, **cfg); return ag.policy(), dt

if a.stage in ('tune', 'final'):
    DF = load_primary(); fn = lambda: SixGSliceEnv(DF, disciplines=4, observable='reactive'); out = []
    if a.stage == 'tune':
        cfg = GRID[a.algo][a.idx]; seeds, ev = TUNE_SEEDS, TUNE_EVAL
    else:
        cfg = json.load(open(R/'tuning_best.json'))[a.algo]; seeds, ev = a.seeds, [0, 1, 2, 3, 4]
    for sd in seeds:
        pol, dt = train(a.algo, cfg, sd, fn); m, _ = eval_policy(fn, pol, seeds=ev)
        out.append(dict(algorithm=a.algo, idx=a.idx, seed=sd, reward=m['reward'], sla_violation_rate=m['sla_violation_rate'], train_s=dt, **cfg)); print(a.algo, cfg, sd, round(m['reward'], 4), flush=True)
    name = f'tune_part_{a.algo}_{a.idx}.csv' if a.stage == 'tune' else f'tuned_final_part_{a.algo}_{a.seeds[0]}.csv'
    pd.DataFrame(out).to_csv(R/name, index=False)
elif a.stage == 'aggregate':
    d = pd.concat([pd.read_csv(f) for f in sorted(R.glob('tune_part_*.csv'))]); best = {}; rows = []
    for algo, g in d.groupby('algorithm'):
        keys = list(GRID[algo][0].keys()); t = g.groupby(keys + ['idx']).reward.agg(['mean', 'std', 'count']).reset_index().sort_values('mean', ascending=False)
        t.insert(0, 'algorithm', algo); rows.append(t); top = GRID[algo][int(t.iloc[0].idx)]; best[algo] = top
    pd.concat(rows).to_csv(R/'table_tuning.csv', index=False); json.dump(best, open(R/'tuning_best.json', 'w'), indent=1); print(json.dumps(best, indent=1))
elif a.stage == 'stats':
    from scipy import stats
    tuned = pd.concat([pd.read_csv(f) for f in sorted(R.glob('tuned_final_part_*.csv'))]); default = pd.read_csv(R/'table_seeds_per_seed.csv')
    b = pd.read_csv(R/'table3_baselines.csv'); b = b[b.observable == 'reactive'].set_index('method'); best = b.drop('Oracle(upper bound)').reward.max(); orc = b.loc['Oracle(upper bound)', 'reward']
    rng = np.random.default_rng(0); rows = []
    for algo in ('DQN', 'PPO'):
        t = tuned[tuned.algorithm == algo].set_index('seed').reward.sort_index(); d0 = default[default.algorithm == algo].set_index('seed').reward.reindex(t.index)
        bs = [rng.choice(t.values, len(t)).mean() for _ in range(10000)]
        rows.append(dict(algorithm=algo, n_seeds=len(t), tuned_mean=t.mean(), tuned_std=t.std(ddof=1), tuned_ci_lo=np.percentile(bs, 2.5), tuned_ci_hi=np.percentile(bs, 97.5),
                         default_mean=d0.mean(), tuned_minus_default=(t-d0).mean(), p_tuned_better_than_default=stats.wilcoxon(t-d0, alternative='greater').pvalue,
                         best_heuristic=best, oracle=orc, seeds_above_heuristic=int((t > best).sum()), p_below_heuristic=stats.wilcoxon(t-best, alternative='less').pvalue,
                         gap_to_oracle_pct=100*(orc-t.mean())/orc, **{f'cfg_{k}': v for k, v in json.load(open(R/'tuning_best.json'))[algo].items()}))
    pd.DataFrame(rows).to_csv(R/'table_tuned_stats.csv', index=False); print(pd.DataFrame(rows).T)

"""E3 summary: continuous PPO (8 training seeds) vs rules and bounds on the same 30 episodes per mix.
Intervals: 95% t-interval across the 8 training seeds (paired differences against each reference)."""
import glob, pathlib, numpy as np, pandas as pd
from scipy import stats
P2 = pathlib.Path(__file__).resolve().parent
ppo = pd.concat(pd.read_csv(f).assign(iters=int(f.split('__')[-1][:-4])) for f in glob.glob(str(P2 / 'C_continuous/out_ppo/*.csv')))
ref = pd.concat(pd.read_csv(f) for f in glob.glob(str(P2 / 'C_continuous/out/*.csv')))
ref = ref[ref.perturbation == 'base'].groupby(['mix', 'seed', 'episode']).mean(numeric_only=True).reset_index()  # slot mean == episode mean (T=64)
rows = []
for (mix, it), g in ppo.groupby(['mix', 'iters']):
    r = ref[ref.mix == mix]; per = g.groupby('train_seed').reward.mean()
    row = {'mix': mix, 'iterations': it, 'n_train_seeds': len(per), 'ppo_mean': per.mean(), 'ppo_sd': per.std()}
    for name, col in [('discrete_oracle', 'discrete_oracle'), ('continuous_bound', 'continuous_best_found'),
                      ('repaired_rule', 'repaired_rule'), ('original_rule', 'original_rule'), ('capped_need', 'capped_need')]:
        row[name] = r[col].mean(); diff = per - r[col].mean()
        h = stats.t.ppf(0.975, len(diff) - 1) * diff.std() / np.sqrt(len(diff))
        row[f'ppo_minus_{name}'] = diff.mean(); row[f'ppo_minus_{name}_ci'] = h
    row['ppo_beats_repaired_seeds'] = int(((per - r.repaired_rule.mean()) > 0).sum())
    rows.append(row)
o = pd.DataFrame(rows).sort_values(['mix', 'iterations']); o.to_csv(P2 / 'C_continuous/ppo_summary.csv', index=False)
pd.set_option('display.width', 250); print(o.round(4).to_string(index=False))
